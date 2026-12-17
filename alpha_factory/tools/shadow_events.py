"""模擬影子盤｜事件型「幣安開新市場後做空」（第十四批 V02 ＋ 第十五批 W01；使用者 2026-12-17 同意加進影子盤）。不下單、不用錢。

事件（規則同 run_batch14.py / run_batch15.py，不改參數）：
- V02 合約幣補上現貨：某 USDT 合約的幣安現貨（同代號）第一根日 K 線比合約第一根晚 ≥ 3 天 → 進場 = 現貨第一天 + 1 天的 00:00 UTC。
- W01 現貨老幣新開合約：USDT 合約第一根日 K 線比同代號現貨晚 ≥ 30 天，且合約第一天成交額 ≥ 2,000 萬 U
  → 進場 = 合約第一根 1 小時 K 線開盤後滿 24 小時的第一個 00:00 UTC。
交易：做空該幣 ＋ 等額做多當月交易宇宙等權籃子；持有 7／14／30 天三份等分；每筆事件 1/10 資金（每份 1/30）。
成本：該幣每邊 0.05% 手續費 ＋ 0.10% 滑價、籃子每邊 0.05% ＋ 0.02%（進場、出場各收一次）。
資金費率先當 0（公開資料庫只有月檔；與 shadow_book.py 相同處理）。

資料：事件偵測與該幣價格直接讀 data.binance.vision（S3 目錄 + 日 K 線檔）；籃子用 data_shadow/d1.parquet（shadow_book.py 每天重建）。
用法：python tools/shadow_events.py        （可重複執行；結果每次從快取全部重算）
輸出：影子盤/事件型/事件清單.csv、每日損益.csv、摘要.json；快取在 影子盤/事件型/_快取/（首日、該幣日 K 線）。"""
import io, json, os, re, sys, time, zipfile, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np, pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "影子盤" / "事件型"; CACHE = OUT / "_快取"; CACHE.mkdir(parents=True, exist_ok=True)
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
WEB = "https://data.binance.vision"
START = date(2026, 12, 1)
DAY = 86400_000
HOLDS = (7, 14, 30)
C_COIN, C_BSK = 0.0005 + 0.0010, 0.0005 + 0.0002          # 每邊
W_EVENT = 0.1


def _get(url, params=None, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:
            time.sleep(3 * 2 ** k)
    raise RuntimeError("download failed: " + url)


def prefixes(p):
    out, marker = [], None
    while True:
        params = {"delimiter": "/", "prefix": p}
        if marker:
            params["marker"] = marker
        t = _get(S3, params).text
        ps = [x for x in re.findall(r"<Prefix>([^<]*)</Prefix>", t) if x != p]
        out += ps
        if "<IsTruncated>true" not in t:
            break
        nm = re.findall(r"<NextMarker>([^<]*)</NextMarker>", t)
        marker = nm[0] if nm else ps[-1]
    return [x.rstrip("/").split("/")[-1] for x in out]


def first_file_date(market, sym):
    """該代號在公開資料庫的第一個日 K 線日檔日期（字串 YYYY-MM-DD），沒有則 None。"""
    t = _get(S3, {"prefix": f"data/{market}/daily/klines/{sym}/1d/", "max-keys": "1"}).text
    m = re.findall(r"-(\d{4}-\d{2}-\d{2})\.zip", t)
    return m[0] if m else None


def kline(market, sym, iv, day):
    q = urllib.parse.quote(sym)
    r = _get(f"{WEB}/data/{market}/daily/klines/{q}/{iv}/{q}-{iv}-{day}.zip")
    if r is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
    if not str(d.iloc[0, 0]).isdigit():
        d = d.iloc[1:]
    d = d.iloc[:, :8].astype(float); d.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
    d["open_time"] = np.where(d.open_time > 1e14, d.open_time // 1000, d.open_time).astype("int64")
    return d


def first_dates():
    fn = CACHE / "首日.json"
    c = json.loads(fn.read_text()) if fn.exists() else {"um": {}, "spot": {}}
    um = [s for s in prefixes("data/futures/um/daily/klines/") if s.endswith("USDT")]
    sp = set(prefixes("data/spot/daily/klines/"))
    todo = [("um", s) for s in um if s not in c["um"]] + [("spot", s) for s in um if s in sp and c["spot"].get(s) is None]
    with ThreadPoolExecutor(16) as ex:
        for (mk, s), v in zip(todo, ex.map(lambda a: first_file_date("futures/um" if a[0] == "um" else "spot", a[1]), todo)):
            c[mk][s] = v
    for s in um:                                    # 沒有現貨的記 None，下次再查（之後可能上現貨）
        c["spot"].setdefault(s, None)
    fn.write_text(json.dumps(c, ensure_ascii=False, indent=0, sort_keys=True))
    return c


def d2ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def ms2d(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date()


def detect(c):
    ev = []
    lo = d2ms(START.isoformat()) - 35 * DAY
    for s, fp in c["um"].items():
        if not fp:
            continue
        fs = c["spot"].get(s)
        if fs and d2ms(fs) >= lo and d2ms(fs) - d2ms(fp) >= 3 * DAY:
            ev.append({"家族": "V02", "幣": s, "事件日": fs, "進場": (date.fromisoformat(fs) + timedelta(days=1)).isoformat()})
        if d2ms(fp) >= lo and fs and d2ms(fp) - d2ms(fs) >= 30 * DAY:
            d1 = kline("futures/um", s, "1d", fp); h1 = kline("futures/um", s, "1h", fp)
            if d1 is None or h1 is None or float(d1.quote_volume.iloc[0]) < 2e7:
                continue
            t0 = int(h1.open_time.min()) + DAY
            ent = -(-t0 // DAY) * DAY                  # 第一個 ≥ t0 的 00:00
            ev.append({"家族": "W01", "幣": s, "事件日": fp, "進場": ms2d(ent).isoformat()})
    return [e for e in ev if date.fromisoformat(e["進場"]) >= START]


def coin_opens(sym, d0, d1):
    """該幣每天 00:00 開盤價（日 K 線 open），d0～d1（含）；快取。"""
    fn = CACHE / f"kl_{sym}.parquet"
    have = pd.read_parquet(fn) if fn.exists() else pd.DataFrame(columns=["day", "open", "close"])
    got = set(have.day)
    rows = []
    d = d0
    while d <= d1:
        if d.isoformat() not in got:
            k = kline("futures/um", sym, "1d", d.isoformat())
            if k is not None:
                rows.append({"day": d.isoformat(), "open": float(k.open.iloc[0]), "close": float(k.close.iloc[0])})
        d += timedelta(days=1)
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("day", keep="last")
        have.to_parquet(fn)
    return have.set_index("day")


def basket_returns(last):
    """當月宇宙（月初前 30 天日成交額中位數 ≥ 2,000 萬 U、上市 ≥ 30 天）等權籃子，每天 00:00→次日 00:00 的報酬。"""
    d1 = pd.read_parquet(ROOT / "data_shadow" / "d1.parquet")
    d1["day"] = d1.open_time.astype("int64") // DAY
    first = d1.groupby("sym").day.min()
    op = d1.pivot_table(index="day", columns="sym", values="open", aggfunc="first")
    qv = d1.pivot_table(index="day", columns="sym", values="quote_volume", aggfunc="first")
    out = {}
    d = START
    while d <= last:
        m0 = date(d.year, d.month, 1); k0 = d2ms(m0.isoformat()) // DAY
        win = qv[(qv.index >= k0 - 30) & (qv.index < k0)]
        uni = [s for s in win.columns if win[s].median() >= 2e7 and first.get(s, 1e12) <= k0 - 30]
        k = d2ms(d.isoformat()) // DAY
        if k in op.index and k + 1 in op.index:
            r = (op.loc[k + 1, uni] / op.loc[k, uni] - 1).dropna()
            if len(r):
                out[d.isoformat()] = float(r.mean())
        d += timedelta(days=1)
    return out


def main():
    c = first_dates()
    ev = detect(c)
    d1 = pd.read_parquet(ROOT / "data_shadow" / "d1.parquet", columns=["open_time"])
    last = ms2d(int(d1.open_time.max())) - timedelta(days=1)      # 最後一天要有次日開盤價
    bsk = basket_returns(last)
    rows, evrows = [], []
    for e in ev:
        ent = date.fromisoformat(e["進場"])
        if ent > last:
            evrows.append({**e, "狀態": "等進場"}); continue
        px = coin_opens(e["幣"], ent, min(ent + timedelta(days=max(HOLDS)), last + timedelta(days=1)))
        tot = 0.0
        for H in HOLDS:
            for i in range(H):
                d = ent + timedelta(days=i); n = d + timedelta(days=1)
                if d > last or d.isoformat() not in px.index or n.isoformat() not in px.index or d.isoformat() not in bsk:
                    break
                rc = px.loc[n.isoformat(), "open"] / px.loc[d.isoformat(), "open"] - 1
                r = -rc + bsk[d.isoformat()]
                cost = (C_COIN + C_BSK) * ((i == 0) + (i == H - 1))
                v = (r - cost) * W_EVENT / len(HOLDS)
                tot += v
                rows.append({"日期": d.isoformat(), "家族": e["家族"], "幣": e["幣"], "持有天數": H, "損益（佔資金）": v})
        done = ent + timedelta(days=max(HOLDS)) <= last + timedelta(days=1)
        evrows.append({**e, "狀態": "已結束" if done else "持有中", "累積損益（佔資金）": tot})
    D = pd.DataFrame(rows, columns=["日期", "家族", "幣", "持有天數", "損益（佔資金）"])
    daily = D.groupby("日期")["損益（佔資金）"].sum().reindex([d for d in sorted(bsk)], fill_value=0.0) if len(bsk) else pd.Series(dtype=float)
    pd.DataFrame(evrows).to_csv(OUT / "事件清單.csv", index=False)
    pd.DataFrame({"日期": daily.index, "淨報酬": daily.values}).to_csv(OUT / "每日損益.csv", index=False)
    D.to_csv(OUT / "逐筆逐日.csv", index=False)
    summ = {"資料到": last.isoformat(), "事件數": len(evrows), "依狀態": pd.Series([r["狀態"] for r in evrows]).value_counts().to_dict() if evrows else {},
            "累積報酬": float((1 + daily).prod() - 1) if len(daily) else 0.0, "天數": int(len(daily)),
            "資金費率": "先當 0（月檔出來後補正）", "規則": "事前登記_第十四批_事件型.md（V02）、事前登記_第十五批_事件型二.md（W01）"}
    (OUT / "摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
