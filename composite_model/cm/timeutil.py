"""時間規則（規格 1.1）：一律 UTC、毫秒、整數。"""
import numpy as np
import pandas as pd

SEC_MS = 1_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
KLINE_BUFFER_MS = 5_000          # K 線收盤後 5 秒才算可得


def to_ms(x) -> int:
    """'2020-01-01' 或 '2020-01-01 08:00:00'（視為 UTC）→ 毫秒整數。"""
    ts = pd.Timestamp(x)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(round(ts.timestamp() * 1000))


def to_dt(ms):
    """毫秒整數 → UTC 時間（畫圖、報告用）。"""
    return pd.to_datetime(np.asarray(ms, dtype="int64"), unit="ms", utc=True)


def fmt(ms) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
