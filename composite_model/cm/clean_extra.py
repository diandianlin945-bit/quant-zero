"""raw → clean（第 3 輪起的新資料）。每筆都有「事件時間」與「可得時間」。可隨時由 raw 重建。缺漏不補值。
- metrics_5m：持倉量、多空比。事件時間 = 該筆時間戳；可得時間 = 時間戳 + 5 分鐘。
- premium_1h：溢價指數，由 1 分鐘收盤值彙總成每小時的「合計、筆數」。事件時間 = 該小時結束；可得時間 = 結束 + 5 秒。
- spot_klines_1h：現貨 1 小時 K 線（同合約 K 線的時間規則）。
- um_panel_1h：其他幣永續 1 小時 K 線的寬表（收盤價、成交額），以及每個幣第一根 K 線的時間。
- stablecoins_1d：穩定幣總供給（每日）。事件時間 = 資料日 00:00 UTC；可得時間 = 次日 00:00 UTC。"""
import json

import numpy as np
import pandas as pd

from cm.clean import KCOLS, _csv
from cm.sources.binance_extra import raw_dir
from cm.store import CLEAN, RAW, log_event, write_clean
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS

MIN_MS = 60_000
METRICS_DELAY_MS = 5 * MIN_MS
MCOLS = ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
         "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]


def _ms(col):
    """時間欄一律轉成毫秒（幣安現貨檔 2025 年起改用微秒；這裡只收毫秒，遇到微秒就換算）。"""
    v = col.astype("int64")
    return np.where(v > 10 ** 14, v // 1000, v)


def build_metrics(symbol, end_ms):
    files = sorted(raw_dir("metrics", symbol).glob("*.zip"))
    parts = []
    for f in files:
        d = _csv(f, MCOLS)
        t = pd.to_datetime(d["create_time"], utc=True)
        ms = (t.astype("int64") // 10 ** 6 if str(t.dtype).endswith("ns, UTC]") else t.astype("datetime64[ms, UTC]").astype("int64")).values
        num = lambda c: pd.to_numeric(d[c], errors="coerce").values
        parts.append(pd.DataFrame({
            "event_time_ms": ms, "available_time_ms": ms + METRICS_DELAY_MS,
            "oi": num("sum_open_interest"), "oi_value": num("sum_open_interest_value"),
            "top_pos_ratio": num("sum_toptrader_long_short_ratio"),        # 大戶持倉多空比
            "top_acct_ratio": num("count_toptrader_long_short_ratio"),     # 大戶帳戶多空比
            "all_acct_ratio": num("count_long_short_ratio"),               # 全體帳戶多空比
            "taker_ratio": num("sum_taker_long_short_vol_ratio"),
        }))
    df = pd.concat(parts, ignore_index=True).sort_values("event_time_ms", kind="stable")
    df = df[df["event_time_ms"] < end_ms]
    # 官方檔案在 2020-09 ～ 2021-05 有整列重複：內容完全相同才去重；若同一時間戳內容不同，停下來
    n0 = len(df)
    df = df.drop_duplicates()
    if df["event_time_ms"].duplicated().any():
        raise RuntimeError("metrics：同一時間戳出現內容不同的列")
    log_event("ingest", {"action": "dedupe", "kind": "metrics_5m", "symbol": symbol, "identical_duplicate_rows_removed": int(n0 - len(df))})
    for m, g in df.groupby(pd.to_datetime(df["event_time_ms"], unit="ms").dt.strftime("%Y-%m")):
        write_clean("metrics_5m", symbol, m, g.reset_index(drop=True))
    return len(df)


def build_premium(symbol, end_ms):
    files = sorted(raw_dir("premium_1m", symbol).glob("*.zip"))
    rows = 0
    for f in files:
        k = _csv(f, KCOLS)
        ot = _ms(k["open_time"])
        c = k["close"].astype(float).values
        hour_end = (ot // HOUR_MS + 1) * HOUR_MS
        g = pd.DataFrame({"h": hour_end, "c": c}).groupby("h")["c"].agg(["sum", "count", "last"]).reset_index()
        out = pd.DataFrame({"event_time_ms": g["h"].values, "available_time_ms": g["h"].values + KLINE_BUFFER_MS,
                            "sum_1m_close": g["sum"].values, "n_minutes": g["count"].values.astype("int64"), "close": g["last"].values})
        out = out[out["event_time_ms"] < end_ms]
        write_clean("premium_1h", symbol, f.stem.split("-1m-")[1], out)
        rows += len(out)
    return rows


def _klines(f):
    k = _csv(f, KCOLS)
    ot = _ms(k["open_time"])
    return pd.DataFrame({
        "event_time_ms": ot + HOUR_MS, "available_time_ms": ot + HOUR_MS + KLINE_BUFFER_MS, "open_time_ms": ot,
        "open": k["open"].astype(float), "high": k["high"].astype(float), "low": k["low"].astype(float), "close": k["close"].astype(float),
        "volume": k["volume"].astype(float), "quote_volume": k["quote_volume"].astype(float), "trades": k["count"].astype("int64"),
        "taker_buy_volume": k["taker_buy_volume"].astype(float), "taker_buy_quote_volume": k["taker_buy_quote_volume"].astype(float)})


def build_spot(symbol, end_ms):
    rows = 0
    for f in sorted(raw_dir("spot_klines_1h", symbol).glob("*.zip")):
        out = _klines(f)
        out = out[out["event_time_ms"] < end_ms]
        write_clean("spot_klines_1h", symbol, f.stem.split("-1h-")[1], out)
        rows += len(out)
    return rows


def build_panel(symbols, end_ms):
    """寬表：列 = 每小時（事件時間 = 收盤時間）；欄 = 幣。成交量為 0 的 K 線視為缺資料（v1.1），不補值。"""
    close, qv, info = {}, {}, {}
    for s in symbols:
        fs = sorted(raw_dir("um_klines_1h", s).glob("*.zip"))
        if not fs:
            continue
        k = pd.concat([_klines(f) for f in fs], ignore_index=True)
        k = k[k["event_time_ms"] < end_ms].drop_duplicates("event_time_ms").set_index("event_time_ms").sort_index()
        if k.empty:
            continue
        zero = (k["volume"] <= 0).values
        info[s] = {"first_open_ms": int(k["open_time_ms"].iloc[0]), "last_close_ms": int(k.index[-1]), "bars": int(len(k)), "zero_volume_bars": int(zero.sum()),
                   "missing_bars_inside": int((k.index[-1] - k.index[0]) // HOUR_MS + 1 - len(k))}
        close[s] = k["close"].where(~zero)
        qv[s] = k["quote_volume"].where(~zero)
    idx = np.arange(min(c.index[0] for c in close.values()), max(c.index[-1] for c in close.values()) + HOUR_MS, HOUR_MS)
    for name, d in (("close", close), ("quote_volume", qv)):
        w = pd.DataFrame({s: v.reindex(idx) for s, v in d.items()}, index=idx)
        w.insert(0, "available_time_ms", idx + KLINE_BUFFER_MS)
        w.insert(0, "event_time_ms", idx)
        write_clean("um_panel_1h", name, "all", w.reset_index(drop=True))
    (CLEAN / "um_panel_1h" / "listing.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    return {"symbols": len(info), "hours": int(len(idx))}


def build_stablecoins(end_ms):
    f = sorted((RAW / "defillama").glob("stablecoincharts_all_*.json"))[-1]
    d = json.loads(f.read_text())
    t = np.array([int(x["date"]) * 1000 for x in d], dtype="int64")
    v = np.array([float(x["totalCirculatingUSD"].get("peggedUSD", np.nan)) for x in d])
    out = pd.DataFrame({"event_time_ms": t, "available_time_ms": t + DAY_MS, "usd_pegged_supply": v})
    out = out[out["available_time_ms"] < end_ms].reset_index(drop=True)      # 資料日整天都要在終點之前
    write_clean("stablecoins_1d", "ALL", "all", out)
    return len(out)


def build_all(symbol, panel_symbols, end_ms):
    n = {"metrics_5m": build_metrics(symbol, end_ms), "premium_1h": build_premium(symbol, end_ms), "spot_klines_1h": build_spot(symbol, end_ms),
         "um_panel_1h": build_panel(panel_symbols, end_ms), "stablecoins_1d": build_stablecoins(end_ms)}
    log_event("ingest", {"action": "build_clean_extra", "symbol": symbol, "rows": n})
    return n
