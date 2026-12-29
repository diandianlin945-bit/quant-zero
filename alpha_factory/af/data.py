"""資料層（站 1）：把逐幣資料排成「8 小時 K 線 × 幣」的寬表。

時間規則（沿用地基 v1.1 cm/timeutil：一律 UTC、毫秒整數）：
- 第 k 根 K 線的開盤時點 b[k]，收盤 b[k]+8h；收盤後 5 秒才算可得 → 第 k 列的訊號只能用到第 k 根（含）為止的資料，
  在 b[k+1]（第 k+1 根開盤）成交。
- 持倉量 oi[k]：第 k 根開盤那一刻的快照（5 分鐘資料在開盤點的那一筆），到第 k 根收盤時早已可得。
- 資金費率 fund[k]：結算時點落在 (b[k], b[k]+8h] 的費率總和 ——由第 k 根期間持有的部位收付。
- 現貨日收盤 spot[k]：只放在「收盤時點 = 00:00 UTC」的那幾列（第 k 根開盤 16:00），其他列是空值。
- 日成交額（宇宙用）：幣安日 K 線；第 d 天的資料在第 d+1 天 00:00 才可得。
資料來源與轉檔：tools/build_panels.py（在使用者電腦上執行，只讀 screen500_v1 / census_v1 的逐幣檔；
不讀多空比欄位，規格第二節不納入）。"""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
BAR_MS = 8 * HOUR_MS
DAY_MS = 86_400_000
ROOT = Path(__file__).resolve().parent.parent


def to_ms(x) -> int:
    ts = pd.Timestamp(x)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.value // 1_000_000)


def fmt(ms, f="%Y-%m-%d %H:%M") -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime(f)


def month_starts(first: str, last: str) -> list[int]:
    return [to_ms(d) for d in pd.date_range(first, last, freq="MS")]


@dataclass
class Panel:
    b: np.ndarray                    # 每根 K 線開盤時點（毫秒）
    syms: list
    f: dict = field(default_factory=dict)   # 欄位名 → (T, C) 陣列
    d1_day: np.ndarray = None        # 日 K 線：日序號（毫秒 // DAY_MS）
    d1_qv: np.ndarray = None         # (D, C) 日成交額
    first_day: np.ndarray = None     # (C,) 第一根日 K 線的日序號（上市日）
    specs: dict = None               # lot / min_notional

    @property
    def T(self):
        return len(self.b)

    @property
    def C(self):
        return len(self.syms)

    def truncated(self, k: int) -> "Panel":
        """只留下第 k 根收盤時已可得的資料（截斷測試、影子盤用）。"""
        t_avail = self.b[k] + BAR_MS
        p = Panel(self.b[:k + 1], self.syms, {n: a[:k + 1] for n, a in self.f.items()})
        keep = (self.d1_day + 1) * DAY_MS <= t_avail
        p.d1_day, p.d1_qv, p.first_day, p.specs = self.d1_day[keep], self.d1_qv[keep], self.first_day, self.specs
        return p


def _wide(df, col, b_index, sym_index, T, C, fill=np.nan):
    out = np.full((T, C), fill, dtype=float)
    i = b_index.get_indexer(df["b"].values)
    j = sym_index.get_indexer(df["sym"].values)
    ok = (i >= 0) & (j >= 0)
    out[i[ok], j[ok]] = df[col].values[ok]
    return out


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(data_dir=None) -> dict:
    d = Path(data_dir or ROOT / "data")
    return {p.name: file_sha(p) for p in sorted(d.glob("*")) if p.suffix in (".parquet", ".json") and p.name != "MANIFEST.json"}


def load(cfg: dict, syms: list | None = None) -> Panel:
    d = ROOT / cfg["data"]["dir"]
    t0, t1 = to_ms(cfg["data"]["load_start"]), to_ms(cfg["data"]["data_end"])
    h8 = pd.read_parquet(d / "h8.parquet")
    h8 = h8[(h8.b >= t0) & (h8.b < t1)]
    if syms is None:
        syms = sorted(h8.sym.unique())
    b = np.arange(t0, t1, BAR_MS, dtype=np.int64)
    bi, si = pd.Index(b), pd.Index(syms)
    T, C = len(b), len(syms)
    P = Panel(b, list(syms))
    for c in ("open", "high", "low", "close", "qv", "tbq", "n"):
        P.f[c] = _wide(h8, c, bi, si, T, C)
    op1 = pd.read_parquet(d / "op1.parquet")
    P.f["open1"] = _wide(op1[(op1.b >= t0) & (op1.b < t1)], "open1", bi, si, T, C)
    oi = pd.read_parquet(d / "oi8.parquet")
    P.f["oi"] = _wide(oi[(oi.b >= t0) & (oi.b < t1)], "oi", bi, si, T, C)
    fu = pd.read_parquet(d / "fund.parquet")
    fu = fu.assign(b=((fu.calc_time.astype("int64") - 1000) // BAR_MS) * BAR_MS)
    fu = fu[(fu.b >= t0) & (fu.b < t1)].groupby(["b", "sym"], as_index=False).funding_rate.sum()
    P.f["fund"] = _wide(fu, "funding_rate", bi, si, T, C, fill=0.0)
    sp = pd.read_parquet(d / "spot_d1.parquet")
    sp = sp.assign(b=sp.open_time.astype("int64") + DAY_MS - BAR_MS)       # 該日最後一根 8 小時 K 線
    sp = sp[(sp.b >= t0) & (sp.b < t1)]
    P.f["spot"] = _wide(sp, "close", bi, si, T, C)
    # 第三批（2026-12-13 事前登記）：掛單簿深度、現貨成交額。檔案不存在時不載入（舊設定不受影響）。
    if (d / "book8.parquet").exists():
        bk = pd.read_parquet(d / "book8.parquet")
        bk = bk[(bk.b >= t0) & (bk.b < t1)]
        for c in ("imb1", "imb5"):
            P.f[c] = _wide(bk, c, bi, si, T, C)
        P.f["nsnap"] = _wide(bk, "nsnap", bi, si, T, C, fill=0.0)
    if (d / "spot_qv_d1.parquet").exists():
        sq = pd.read_parquet(d / "spot_qv_d1.parquet")
        sq = sq.assign(b=sq.open_time.astype("int64") + DAY_MS - BAR_MS)    # 與現貨收盤價同一規則：放在該日最後一根
        sq = sq[(sq.b >= t0) & (sq.b < t1)]
        P.f["spot_qv"] = _wide(sq, "quote_volume", bi, si, T, C)
        if "taker_buy_quote" in sq.columns:                               # 第四批：現貨主動買入額
            P.f["spot_tbq"] = _wide(sq, "taker_buy_quote", bi, si, T, C)
    # 第七批：DeFiLlama 每日鎖倉量／手續費。第 day 天的值延後一天才可得 → 放在第 day+1 天開盤 16:00 那根（收盤 = day+2 的 00:00）。
    for fn_, col in (("tvl_d1.parquet", "tvl"), ("fees_d1.parquet", "fees")):
        if (d / fn_).exists():
            x = pd.read_parquet(d / fn_)
            x = x.assign(b=(x.day.astype("int64") + 2) * DAY_MS - BAR_MS)
            x = x[(x.b >= t0) & (x.b < t1)]
            P.f[col] = _wide(x, col, bi, si, T, C)
    if (d / "liq_d1.parquet").exists():                                   # 第二十九批：Coinalyze 每日強制平倉量（幣數量；多單 ll、空單 ls）；當日值隔日 00:00 才可得 → 放在該日最後一根
        lq = pd.read_parquet(d / "liq_d1.parquet")
        lq = lq.assign(b=lq.day.astype("int64") * DAY_MS + DAY_MS - BAR_MS)
        lq = lq[(lq.b >= t0) & (lq.b < t1)]
        for c in ("ll", "ls"):
            P.f["liq_" + c] = _wide(lq, c, bi, si, T, C)
    if (d / "xex_d1.parquet").exists():                                   # 第三十四批：三家交易所每日 OI（美元）與資金費率（oi_a/oi_b/oi_o、fr_a/fr_b/fr_o）
        xx = pd.read_parquet(d / "xex_d1.parquet")
        xx = xx.assign(b=xx.day.astype("int64") * DAY_MS + DAY_MS - BAR_MS)
        xx = xx[(xx.b >= t0) & (xx.b < t1)]
        for c in ("oi_a", "oi_b", "oi_o", "fr_a", "fr_b", "fr_o"):
            P.f["x_" + c] = _wide(xx.dropna(subset=[c]), c, bi, si, T, C)
    if (d / "large8.parquet").exists():                                   # 第八批：逐筆大單（每根 8 小時 K 線內前 1% 的成交）
        lg = pd.read_parquet(d / "large8.parquet")
        lg = lg[(lg.b >= t0) & (lg.b < t1)]
        for c in ("lb", "ls", "ab", "as"):
            P.f["lg_" + c] = _wide(lg, c, bi, si, T, C)
    if (d / "supply_d1.parquet").exists():                                # 第十二批：CoinGecko 流通量（第 day 天 00:00 的值，延後一天 → 第 day+1 天 00:00 決定）
        su = pd.read_parquet(d / "supply_d1.parquet")
        su = su.assign(b=(su.day.astype("int64") + 1) * DAY_MS - BAR_MS)
        su = su[(su.b >= t0) & (su.b < t1)]
        P.f["supply"] = _wide(su, "supply", bi, si, T, C)
    if (d / "chain_d1.parquet").exists():                                 # 第十三批：DeFiLlama 公鏈資料（同第七批：延後一天）
        ch = pd.read_parquet(d / "chain_d1.parquet")
        ch = ch.assign(b=(ch.day.astype("int64") + 2) * DAY_MS - BAR_MS)
        ch = ch[(ch.b >= t0) & (ch.b < t1)]
        for c in ("stable", "dexvol", "fees"):
            P.f["ch_" + c] = _wide(ch.dropna(subset=[c]), c, bi, si, T, C)
    if (d / "holders_d1.parquet").exists():                               # 第二十二批：DeFiLlama 持有者收入（同第七批：延後一天）
        ho = pd.read_parquet(d / "holders_d1.parquet")
        ho = ho.assign(b=(ho.day.astype("int64") + 2) * DAY_MS - BAR_MS)
        ho = ho[(ho.b >= t0) & (ho.b < t1)]
        for c in ("hrev", "fees"):
            P.f["ho_" + c] = _wide(ho.dropna(subset=[c]), c, bi, si, T, C)
    d1 = pd.read_parquet(d / "d1.parquet")
    d1 = d1[d1.sym.isin(syms)].assign(day=lambda x: x.open_time.astype("int64") // DAY_MS)
    first = d1.groupby("sym").day.min().reindex(syms)
    d1 = d1[d1.day * DAY_MS < t1]
    days = np.arange(d1.day.min(), t1 // DAY_MS)
    P.d1_day = days
    qv = d1.pivot_table(index="day", columns="sym", values="quote_volume", aggfunc="first").reindex(index=days, columns=syms)
    P.d1_qv = qv.values.astype(float)
    P.first_day = first.values.astype(float)
    P.specs = load_specs(d, syms, P.f["close"])
    return P


def load_specs(d: Path, syms, close) -> dict:
    """幣安各合約的最小下單數量（lot）與最低名目金額。來源：2026-11-03 幣安合約規格快照（quant9_neil/data/instruments.json）。
    已下架、快照裡沒有的合約：最低名目金額用 5 U；數量精度用「價格的數量級」推估（使 1 個最小單位約值 0.01–0.1 U），
    見 實作說明.md。"""
    js = json.loads((d / "instruments_binance_2026-11-03.json").read_text())["binance"]
    by_inst = {v["inst_id"]: v for v in js.values()}
    lot = np.zeros(len(syms))
    mq = np.zeros(len(syms))
    mn = np.zeros(len(syms))
    known = np.zeros(len(syms), dtype=bool)
    for j, s in enumerate(syms):
        v = by_inst.get(s)
        if v:
            lot[j] = float(v["lot"])
            mq[j] = float(v.get("min_size") or v["lot"])
            mn[j] = float(v["min_notional"])
            known[j] = True
        else:
            px = close[:, j][np.isfinite(close[:, j])]
            p = float(np.median(px)) if len(px) else 1.0
            lot[j] = 10.0 ** np.floor(np.log10(0.1 / p)) if p > 0 else 1.0
            mq[j] = lot[j]
            mn[j] = 5.0
    return {"lot": lot, "min_qty": mq, "min_notional": mn, "known": known}
