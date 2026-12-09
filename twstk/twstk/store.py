"""On-disk storage and the normalized daily panel.

Normalized columns (one row per stock per trading day):
  date, stock_id, open, high, low, close, volume (shares), amount (NTD),
  trades, change (TWSE/TPEx 漲跌價差, close - reference), source
Prices are raw (not adjusted). Adjustment lives in corpactions.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from . import config

COLS = ["date", "stock_id", "open", "high", "low", "close", "volume", "amount", "trades",
        "change", "source"]

FINMIND_MAP = {"Trading_Volume": "volume", "Trading_money": "amount", "max": "high",
               "min": "low", "spread": "change", "Trading_turnover": "trades"}


def normalize_finmind_price(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=COLS)
    d = df.rename(columns=FINMIND_MAP).copy()
    d["date"] = pd.to_datetime(d["date"])
    d["stock_id"] = d["stock_id"].astype(str)
    d["source"] = "finmind"
    return clean(d)


def clean(d: pd.DataFrame) -> pd.DataFrame:
    for c in ("open", "high", "low", "close", "volume", "amount", "trades", "change"):
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # no trade that day -> prices unknown (FinMind/TWSE report 0 or blanks)
    notrade = (d["volume"].fillna(0) <= 0) | (d["close"].fillna(0) <= 0)
    d.loc[notrade, ["open", "high", "low", "close"]] = np.nan
    for c in ("open", "high", "low"):
        d.loc[d[c] <= 0, c] = np.nan
    d = d[COLS].drop_duplicates(["date", "stock_id"], keep="last")
    return d.sort_values(["stock_id", "date"]).reset_index(drop=True)


def price_path(stock_id: str) -> Path:
    return config.PRICE_DIR / f"{stock_id}.parquet"


def save_price(stock_id: str, df: pd.DataFrame) -> None:
    config.PRICE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = price_path(stock_id).with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(price_path(stock_id))


def daily_path(day: pd.Timestamp) -> Path:
    return config.DAILY_DIR / f"{pd.Timestamp(day):%Y%m%d}.parquet"


def save_daily(day: pd.Timestamp, df: pd.DataFrame) -> None:
    config.DAILY_DIR.mkdir(parents=True, exist_ok=True)
    p = daily_path(day)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)


def load_history(stock_ids: Optional[Iterable[str]] = None, since: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    files = sorted(config.PRICE_DIR.glob("*.parquet"))
    if stock_ids is not None:
        want = set(stock_ids)
        files = [f for f in files if f.stem in want]
    parts = [pd.read_parquet(f) for f in files]
    if since is not None:
        parts = [p[pd.to_datetime(p["date"]) >= since] for p in parts]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=COLS)
    return pd.concat(parts, ignore_index=True)


def load_dailies(after: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    files = sorted(config.DAILY_DIR.glob("*.parquet"))
    if after is not None:
        files = [f for f in files if pd.Timestamp(f.stem) > after]
    parts = [pd.read_parquet(f) for f in files]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=COLS)
    return pd.concat(parts, ignore_index=True)


def load_raw_panel(since: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """FinMind history + official daily files (official wins on overlapping days)."""
    hist = load_history(since=since)
    daily = load_dailies(after=since - pd.Timedelta(days=1) if since is not None else None)
    if daily.empty:
        panel = hist
    else:
        panel = pd.concat([hist, daily], ignore_index=True)
        panel = panel.drop_duplicates(["date", "stock_id"], keep="last")
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.sort_values(["stock_id", "date"]).reset_index(drop=True)


def trading_days(panel: pd.DataFrame, min_stocks: int = 50) -> pd.DatetimeIndex:
    """A day counts as a trading day when a meaningful number of stocks traded."""
    traded = panel[panel["volume"].fillna(0) > 0].groupby("date").size()
    return pd.DatetimeIndex(sorted(traded[traded >= min_stocks].index))
