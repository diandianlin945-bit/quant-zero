"""Which stocks to download: listed + OTC common stocks (4-digit codes),
including every stock delisted since HISTORY_START (survivorship-bias free).
"""
from __future__ import annotations

import re

import pandas as pd

from . import config
from .finmind import FinMind

CODE_RE = re.compile(r"^[1-9]\d{3}$")   # 4 digits, not starting with 0 (00xx = ETFs)
NON_COMMON = ("ETF", "ETN", "受益", "存託憑證", "指數", "權證", "特別股", "Index")


def is_common_code(code: str) -> bool:
    return bool(CODE_RE.match(str(code)))


def listed(fm: FinMind) -> pd.DataFrame:
    info = fm.get("TaiwanStockInfo")
    info = info[info["type"].isin(["twse", "tpex"])]
    info = info[info["stock_id"].astype(str).map(is_common_code)]
    cat = info["industry_category"].astype(str)
    bad = cat.apply(lambda c: any(k in c for k in NON_COMMON))
    info = info[~bad]
    info = (info.sort_values("date").groupby("stock_id", as_index=False)
                .agg(name=("stock_name", "last"), market=("type", "last"),
                     industry=("industry_category", "last")))
    info["delist_date"] = pd.NaT
    return info


def delisted(fm: FinMind) -> pd.DataFrame:
    d = fm.get("TaiwanStockDelisting")
    if d.empty:
        return pd.DataFrame(columns=["stock_id", "name", "market", "industry", "delist_date"])
    d = d[d["stock_id"].astype(str).map(is_common_code)].copy()
    d["delist_date"] = pd.to_datetime(d["date"])
    d = d[d["delist_date"] >= pd.Timestamp(config.HISTORY_START)]
    d = (d.sort_values("delist_date").groupby("stock_id", as_index=False)
           .agg(name=("stock_name", "last"), delist_date=("delist_date", "last")))
    d["market"] = "delisted"
    d["industry"] = ""
    return d


def build(fm: FinMind) -> pd.DataFrame:
    a = listed(fm)
    b = delisted(fm)
    # A code can be delisted and later reused by another company: keep both facts.
    b = b[~b["stock_id"].isin(a["stock_id"])] if not a.empty else b
    uni = pd.concat([a, b], ignore_index=True)
    return uni.sort_values("stock_id").reset_index(drop=True)
