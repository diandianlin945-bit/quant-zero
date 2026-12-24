"""模擬影子盤（事前登記_模擬影子盤.md）。不下單、不用錢。
每次執行：補齊 2026-12-01 起所有還沒處理、且幣安公開日檔已出的日子 → 重算紙上損益與限價單成交模擬 → 寫 影子盤/。
用法：python tools/shadow_book.py        （可重複執行；已處理的日子會跳過）
環境變數：AF_SHADOW_DIR（預設 /mnt/project-files/alpha_factory_data/shadow）放每日彙整檔；NP 並行數（預設 8）。"""
import os, sys, io, json, time, zipfile, urllib.parse, copy
from pathlib import Path
from datetime import date, timedelta
import numpy as np, pandas as pd, requests, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SH = Path(os.environ.get("AF_SHADOW_DIR", "/mnt/project-files/alpha_factory_data/shadow"))
PARTS = SH / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/shadow_tmp"); TMP.mkdir(exist_ok=True)
START = date(2026, 12, 1)
H8, DAY = 8 * 3600_000, 86400_000
BASE = "https://data.binance.vision/data/futures/um/daily"
KL = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote"]
MAKER_FEE = 0.0002


def _get(url, path=None, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120, stream=path is not None)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if path is None:
                return r.content
            with open(path, "wb") as f:
                for ch in r.iter_content(1 << 22):
                    f.write(ch)
            return path
        except Exception:
            time.sleep(3 * 2 ** k)
    raise RuntimeError("download failed: " + url)


def available(d):
    s = d.isoformat()
    return all(requests.head(f"{BASE}/{kind}/BTCUSDT/{iv}BTCUSDT-{nm}-{s}.zip", timeout=30).status_code == 200
               for kind, iv, nm in (("klines", "1h/", "1h"), ("klines", "1d/", "1d"), ("aggTrades", "", "aggTrades")))


def universe_syms():
    """最近 45 天日成交額中位數 ≥ 500 萬 U 的幣（月宇宙門檻 2,000 萬，留餘裕）。"""
    d1 = pd.read_parquet(ROOT / "data" / "d1.parquet")
    extra = sorted(PARTS.glob("d1_*.parquet"))
    if extra:
        d1 = pd.concat([d1] + [pd.read_parquet(p) for p in extra], ignore_index=True)
    t = d1.open_time.max() - 45 * DAY
    m = d1[d1.open_time >= t].groupby("sym").quote_volume.median()
    return sorted(m[m >= 5e6].index.astype(str))


def _kl(sym, iv, s):
    q = urllib.parse.quote(sym)
    b = _get(f"{BASE}/klines/{q}/{iv}/{q}-{iv}-{s}.zip")
    if b is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(b))
    d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
    if not str(d.iloc[0, 0]).isdigit():
        d = d.iloc[1:]
    d = d.iloc[:, :11]; d.columns = KL; d["sym"] = sym
    return d


def _agg(sym, s):
    """逐筆：每根 8 小時的大單彙整（同 tools/aggtrades_large.py：每根內前 1% 名目金額）＋ 前 8 小時每分鐘最低／最高／最後價。"""
    import pyarrow.csv as pc
    q = urllib.parse.quote(sym)
    fn = TMP / f"{sym}_{s}.zip"
    if _get(f"{BASE}/aggTrades/{q}/{q}-aggTrades-{s}.zip", fn) is None:
        return None, None
    try:
        z = zipfile.ZipFile(fn); f = z.open(z.namelist()[0])
        hdr = not f.peek(20)[:1].isdigit()
        names = None if hdr else ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
        tb = pc.read_csv(f, read_options=pc.ReadOptions(column_names=names, block_size=1 << 24, use_threads=False),
                         convert_options=pc.ConvertOptions(include_columns=["price", "quantity", "transact_time", "is_buyer_maker"],
                                                           column_types={"is_buyer_maker": "bool", "price": "float64", "quantity": "float64", "transact_time": "int64"}))
    finally:
        try: os.remove(fn)
        except OSError: pass
    ts = tb.column("transact_time").to_numpy().astype("int64"); ts = np.where(ts > 10**14, ts // 1000, ts)
    px = tb.column("price").to_numpy(); x = px * tb.column("quantity").to_numpy()
    sl = tb.column("is_buyer_maker").to_numpy(zero_copy_only=False).astype(bool)
    bb = (ts // H8) * H8
    rows = []
    for u in np.unique(bb):
        m = bb == u; xm, sm = x[m], sl[m]
        thr = np.quantile(xm, 0.99); L = xm >= thr
        rows.append((sym, int(u), xm[L & ~sm].sum(), xm[L & sm].sum(), xm[~sm].sum(), xm[sm].sum(), int(L.sum()), int(len(xm))))
    lg = pd.DataFrame(rows, columns=["sym", "b", "lb", "ls", "ab", "as", "nlarge", "ntr"])
    d0 = (ts.min() // DAY) * DAY
    mi = (ts - d0) // 60000
    k = mi < 480
    mn = pd.DataFrame({"m": mi[k], "p": px[k]}).groupby("m").p.agg(["min", "max", "last"]).reset_index()
    mn.insert(0, "sym", sym); mn.insert(1, "day0", int(d0))
    return lg, mn


def _one(job):
    sym, s = job
    try:
        h = _kl(sym, "1h", s); d = _kl(sym, "1d", s)
        lg, mn = _agg(sym, s) if h is not None else (None, None)
        return sym, h, d, lg, mn, None
    except Exception as e:
        return sym, None, None, None, None, repr(e)[:200]


def process_day(d, syms):
    s = d.isoformat()
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(os.environ.get("NP", 8)), maxtasksperchild=30) as p:
        res = p.map(_one, [(x, s) for x in syms], chunksize=1)
    errs = [(r[0], r[5]) for r in res if r[5]]
    if len(errs) > 3:
        raise RuntimeError(f"{s}: {len(errs)} 幣失敗，例如 {errs[:3]}")
    H = pd.concat([r[1] for r in res if r[1] is not None], ignore_index=True)
    for c in ["open_time"]:
        H[c] = pd.to_numeric(H[c]).astype("int64"); H[c] = np.where(H[c] > 1e14, H[c] // 1000, H[c])
    for c in ["open", "high", "low", "close", "quote_volume", "taker_buy_quote"]:
        H[c] = pd.to_numeric(H[c]).astype(float)
    H["b"] = (H.open_time // H8) * H8
    h8 = H.groupby(["sym", "b"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                                    qv=("quote_volume", "sum"), tbq=("taker_buy_quote", "sum"), n=("open", "size")).reset_index()
    o1 = H[H.open_time % H8 == 3600_000]; o1 = pd.DataFrame({"b": o1.open_time.values - 3600_000, "open1": o1.open.values, "sym": o1.sym.values})
    D1 = pd.concat([r[2] for r in res if r[2] is not None], ignore_index=True)
    D1["open_time"] = pd.to_numeric(D1.open_time).astype("int64"); D1["open_time"] = np.where(D1.open_time > 1e14, D1.open_time // 1000, D1.open_time)
    for c in ["open", "high", "low", "close", "quote_volume", "taker_buy_quote"]:
        D1[c] = pd.to_numeric(D1[c]).astype(float)
    D1 = D1[["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote", "sym"]]
    LG = pd.concat([r[3] for r in res if r[3] is not None], ignore_index=True)
    MN = pd.concat([r[4] for r in res if r[4] is not None], ignore_index=True)
    # 對帳：逐筆的主動買入總額 vs K 線主動買入額（應幾乎相同）
    chk = LG.groupby(["sym", "b"])["ab"].sum().reset_index().merge(h8[["sym", "b", "tbq"]], on=["sym", "b"])
    ok = float(((chk.ab - chk.tbq).abs() / chk.tbq.clip(lower=1) < 0.01).mean()) if len(chk) else 0.0
    for nm, df in (("h8", h8), ("op1", o1), ("d1", D1), ("large8", LG), ("min", MN)):
        t = PARTS / f"{nm}_{s}.parquet.tmp"; df.to_parquet(t); os.replace(t, PARTS / f"{nm}_{s}.parquet")
    (PARTS / f"done_{s}.json").write_text(json.dumps({"幣數": len(syms), "失敗": errs, "逐筆對帳一致比例": ok}, ensure_ascii=False))
    return ok


def build_data_dir():
    dd = ROOT / "data_shadow"; dd.mkdir(exist_ok=True)
    for p in (ROOT / "data").glob("*"):
        if p.name not in ("h8.parquet", "op1.parquet", "d1.parquet", "large8.parquet"):
            t = dd / p.name
            if not t.exists():
                t.symlink_to(p.resolve())
    for nm in ("h8", "op1", "d1", "large8"):
        base = pd.read_parquet(ROOT / "data" / f"{nm}.parquet")
        ex = [pd.read_parquet(p) for p in sorted(PARTS.glob(f"{nm}_*.parquet"))]
        if nm == "large8":
            ex = [e[[c for c in base.columns if c in e.columns]] for e in ex]
        df = pd.concat([base] + [e[base.columns] for e in ex], ignore_index=True)
        df["sym"] = df.sym.astype("string")
        key = ["sym", "open_time"] if nm == "d1" else ["sym", "b"]
        df.drop_duplicates(key, keep="last").to_parquet(dd / f"{nm}.parquet")
    return dd


def evaluate(last_day):
    from af import precompute
    from af.candidates import load_candidates
    from af.runner import run_candidate
    from af.data import to_ms, DAY_MS
    cfg = copy.deepcopy(yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text()))
    cfg["data"]["dir"] = "data_shadow"; cfg["data"]["data_end"] = (last_day + timedelta(days=1)).isoformat()
    P, U, S, _ = precompute.setup(cfg)
    c6, _ = load_candidates(ROOT / "設定" / "families_batch6.yaml"); c8, _ = load_candidates(ROOT / "設定" / "families_batch8.yaml")
    want = {"B_F07_taker_imbalance|L3|1d_buf|n20": "F07 搶買訊號", "M01_large_taker|L3|1d_buf|n20": "M01 大單 L3", "M01_large_taker|L7|1d_buf|n20": "M01 大單 L7"}
    cands = [c for c in c6 + c8 if c.cid in want]
    start = to_ms(START.isoformat()); k0 = int(np.searchsorted(P.b, start - 10 * DAY_MS))
    fee = cfg["costs"]["fee"]
    daily_rows, summ, f07_eng = [], {}, None
    for c in cands:
        for cap in (1e6, 1e5):
            d, eng = run_candidate(P, c, U, S, k0, P.T, cap, fee)
            d = d[d.index >= start // DAY_MS]
            if cap == 1e6:
                for day, r in d.iterrows():
                    daily_rows.append({"日期": pd.to_datetime(day * DAY_MS, unit="ms").date().isoformat(), "訊號": want[c.cid],
                                       "淨報酬": float(r.net), "成本": float(r.fee + r.slip)})
                if c.cid.startswith("B_F07"):
                    f07_eng = eng
            summ.setdefault(want[c.cid], {})[f"{int(cap/1e4)}萬U累積"] = float((1 + d.net).prod() - 1)
    # 限價單模擬（F07、100 萬 U）
    lim = []
    mins = {p.stem.split("_")[1]: p for p in PARTS.glob("min_*.parquet")}
    F = pd.DataFrame(f07_eng.fills, columns=["k", "j", "dq", "px", "fee", "slip"])
    F["b"] = P.b[F.k.values]; F = F[F.b >= start]
    for s, g in F.groupby(F.b // DAY_MS):
        ds = pd.to_datetime(s * DAY_MS, unit="ms").date().isoformat()
        if ds not in mins:
            continue
        mn = pd.read_parquet(mins[ds]); mn = {k: v.set_index("m") for k, v in mn.groupby("sym")}
        for r in g.itertuples():
            sym = P.syms[r.j]; side = np.sign(r.dq); p0 = P.f["open"][r.k, r.j]; notional = abs(r.dq) * p0
            taker = (r.fee + r.slip) / notional if notional else np.nan
            m = mn.get(sym)
            if m is None or not np.isfinite(p0):
                continue
            def filled(T):
                w = m[m.index < T]
                return bool(len(w)) and bool((w["min"] < p0).any() if side > 0 else (w["max"] > p0).any())
            f60, f480 = filled(60), filled(480)
            if f60:
                cost = MAKER_FEE
            else:
                w = m[m.index < 60]
                p60 = float(w["last"].iloc[-1]) if len(w) else p0
                cost = side * (p60 / p0 - 1) + taker
            lim.append({"日期": ds, "幣": sym, "方向": "買" if side > 0 else "賣", "名目U": notional, "1小時成交": f60, "8小時成交": f480,
                        "限價策略成本": cost, "直接吃單成本": taker})
    L = pd.DataFrame(lim)
    if len(L):
        wv = L["名目U"]
        summ["限價單模擬（F07）"] = {"筆數": len(L), "1小時成交率": float(L["1小時成交"].mean()), "8小時成交率": float(L["8小時成交"].mean()),
                                "限價策略平均成本bps": float((L["限價策略成本"] * wv).sum() / wv.sum() * 1e4),
                                "直接吃單平均成本bps": float((L["直接吃單成本"] * wv).sum() / wv.sum() * 1e4)}
    summ["資料到"] = last_day.isoformat(); summ["天數"] = len({r["日期"] for r in daily_rows}); summ["資金費率"] = "先當 0（月檔出來後由每月新考卷補正）"
    out = ROOT / "影子盤"; out.mkdir(exist_ok=True)
    pd.DataFrame(daily_rows).to_csv(out / "每日損益.csv", index=False)
    L.to_csv(out / "限價單模擬.csv", index=False)
    (out / "摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    return summ


if __name__ == "__main__":
    done = {p.stem.split("_")[1] for p in PARTS.glob("done_*.json")}
    d, new = START, []
    syms = universe_syms()
    while d < date.today():
        s = d.isoformat()
        if s not in done:
            if not available(d):
                print("尚未發布：", s, flush=True); break
            t = time.time(); ok = process_day(d, syms); new.append(s)
            print(f"{s} 完成 {int(time.time()-t)} 秒，逐筆對帳一致 {ok:.3f}", flush=True)
        d += timedelta(days=1)
    last = max({p.stem.split("_")[1] for p in PARTS.glob("done_*.json")})
    build_data_dir()
    print(json.dumps(evaluate(date.fromisoformat(last)), ensure_ascii=False, indent=1, default=float))
    print("新處理：", new)
