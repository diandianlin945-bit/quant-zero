"""raw → clean。每筆資料都有「事件時間」與「可得時間」（規格 1.1）。可隨時由 raw 重建。"""
import io
import zipfile

import pandas as pd

from cm.store import RAW, write_clean, log_event
from cm.timeutil import HOUR_MS, KLINE_BUFFER_MS

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
         "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def _csv(path, cols):
    with zipfile.ZipFile(path) as z:
        txt = z.read(z.namelist()[0]).decode()
    header = not txt[:1].isdigit()
    df = pd.read_csv(io.StringIO(txt), header=0 if header else None)
    df.columns = cols[: len(df.columns)]
    return df


def build(symbol):
    n = {}
    files = sorted((RAW / "binance_um" / "klines_1h" / symbol).glob("*.zip"))
    rows = 0
    for f in files:
        k = _csv(f, KCOLS)
        out = pd.DataFrame({
            "event_time_ms": k["open_time"].astype("int64") + HOUR_MS,          # 事件時間 = 收盤時間
            "available_time_ms": k["open_time"].astype("int64") + HOUR_MS + KLINE_BUFFER_MS,
            "open_time_ms": k["open_time"].astype("int64"),
            "open": k["open"].astype(float), "high": k["high"].astype(float),
            "low": k["low"].astype(float), "close": k["close"].astype(float),
            "volume": k["volume"].astype(float), "quote_volume": k["quote_volume"].astype(float),
            "trades": k["count"].astype("int64"),
            "taker_buy_volume": k["taker_buy_volume"].astype(float),
            "taker_buy_quote_volume": k["taker_buy_quote_volume"].astype(float),
        })
        write_clean("klines_1h", symbol, f.stem.split("-1h-")[1], out)
        rows += len(out)
    n["klines_1h"] = rows
    files = sorted((RAW / "binance_um" / "funding" / symbol).glob("*.zip"))
    rows = 0
    for f in files:
        d = _csv(f, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        out = pd.DataFrame({
            "event_time_ms": d["calc_time"].astype("int64"),                    # 事件時間 = 結算時點
            "available_time_ms": d["calc_time"].astype("int64"),                # 結算時點才可得
            "funding_rate": d["last_funding_rate"].astype(float),
            "interval_hours": d["funding_interval_hours"].astype("int64"),
        })
        write_clean("funding", symbol, f.stem.split("-fundingRate-")[1], out)
        rows += len(out)
    n["funding"] = rows
    log_event("ingest", {"action": "build_clean", "symbol": symbol, "rows": n})
    return n
