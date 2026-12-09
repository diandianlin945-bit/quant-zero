"""Step 5: can the day-trade short candidates actually be sold first? (record only)

Morning (before the open): every stock's Sinopac contract status is saved,
including day_trade (Yes = may sell first, OnlyBuy, No), reference and limit
prices, suspension / disposition flags.
After the close: the candidates of the research's D5/G4 rule for that day —
previous day closed up >= 9.5% (core.rcc), price <= 50 and 20-day median value
>= 50M (core.eligD) — get their open, close, high, low, whether they were
in the research D5 pick (open gap < 9.5%, top 5 by gap), whether they were
locked limit-up at the close / all day, and whether they could be sold first.
No order is ever placed.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, rules

log = logging.getLogger("twstk")
FIELDS = ("code", "name", "exchange", "category", "day_trade", "reference", "limit_up", "limit_down",
          "trading_suspended", "disposition_level", "attention_flag", "margin_shortable", "sbl_shortable",
          "below_ref_shortable", "short_selling_balance", "update_date")
LEDGER = "daytrade.csv"


def dir_() -> Path:
    d = config.DATA / "daytrade"
    d.mkdir(parents=True, exist_ok=True)
    return d


def contracts_path(day: pd.Timestamp):
    return dir_() / f"contracts_{pd.Timestamp(day):%Y%m%d}.parquet"


def _val(x):
    if x is None:
        return None
    s = str(x)
    for p in ("DayTrade.", "Exchange."):
        s = s.replace(p, "")
    return s


def dump_contracts(api, day: pd.Timestamp) -> int:
    rows = []
    stocks = api.Contracts.Stocks
    groups = []
    for ex in ("TSE", "OTC"):
        try:
            groups.append(getattr(stocks, ex))
        except Exception:
            pass
    if not groups:
        groups = list(stocks)
    for g in groups:
        for c in g:
            code = str(getattr(c, "code", ""))
            if not (len(code) == 4 and code[0] != "0" and code.isdigit()):
                continue
            rows.append({f: _val(getattr(c, f, None)) if f in ("day_trade", "exchange", "update_date")
                         else getattr(c, f, None) for f in FIELDS})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(contracts_path(day), index=False)
    log.info("contracts dumped: %d stocks, day_trade=Yes %d", len(df),
             int((df.get("day_trade", pd.Series(dtype=str)) == "Yes").sum()) if len(df) else 0)
    return len(df)


def candidates(core, T: pd.Timestamp) -> list:
    """D5/G4 universe for the day after T (core.py definitions)."""
    m = core.eligD.loc[T] & (core.rcc.loc[T] >= 0.095)
    return sorted(m.index[m.fillna(False).astype(bool)])


def record_day(core, day_rows: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    dates = core.adj.index
    if day not in dates:
        return pd.DataFrame()
    i = dates.get_loc(day)
    if i == 0:
        return pd.DataFrame()
    T = dates[i - 1]
    cands = candidates(core, T)
    p = contracts_path(day)
    con = pd.read_parquet(p).set_index("code") if p.exists() else pd.DataFrame()
    rows = day_rows.set_index("stock_id")
    out = []
    for sid in cands:
        r = rows.loc[sid] if sid in rows.index else None
        o = float(r["open"]) if r is not None else np.nan
        c = float(r["close"]) if r is not None else np.nan
        hi = float(r["high"]) if r is not None else np.nan
        lo = float(r["low"]) if r is not None else np.nan
        ref = float(r["close"] - r["change"]) if (r is not None and pd.notna(r["change"]) and pd.notna(r["close"])) \
            else float(core.c.loc[T, sid]) if sid in core.c.columns else np.nan
        k = con.loc[sid] if (len(con) and sid in con.index) else None
        lu = float(k["limit_up"]) if (k is not None and pd.notna(k.get("limit_up"))) else \
            (rules.limit_up(ref) if ref > 0 else np.nan)
        gap = float(core.rco.loc[day, sid]) if sid in core.rco.columns else np.nan
        bad = bool(core.bad.loc[day, sid]) if sid in core.bad.columns else False
        out.append({
            "date": f"{day:%Y-%m-%d}", "signal_date": f"{T:%Y-%m-%d}", "stock_id": sid,
            "name": (k.get("name") if k is not None else None),
            "day_trade": (k.get("day_trade") if k is not None else None),
            "can_short_first": (k.get("day_trade") == "Yes") if k is not None else None,
            "contract_update": (k.get("update_date") if k is not None else None),
            "trading_suspended": (k.get("trading_suspended") if k is not None else None),
            "disposition_level": (k.get("disposition_level") if k is not None else None),
            "ref": ref, "open": o, "high": hi, "low": lo, "close": c, "limit_up": lu, "gap": gap,
            "d5_signal": bool(pd.notna(gap) and gap < 0.095 and not bad),
            "locked_close": bool(c >= lu - 1e-9) if (c > 0 and lu > 0) else None,
            "locked_all_day": bool(lo >= lu - 1e-9) if (lo > 0 and lu > 0) else None,
            "short_open_to_close_gross": (1 - c / o) if (o > 0 and c > 0) else np.nan,
        })
    df = pd.DataFrame(out)
    if len(df):   # research D5 shorts only the 5 largest opening gaps among the signals (core.topn on rco)
        g = df["gap"].where(df["d5_signal"])
        df["d5_pick"] = g.rank(ascending=False, method="first") <= 5
    led = config.PAPER / LEDGER
    old = pd.read_csv(led, dtype={"stock_id": str}) if led.exists() else pd.DataFrame()
    if len(df):
        allr = pd.concat([old, df], ignore_index=True) if len(old) else df
        allr = allr.drop_duplicates(["date", "stock_id"], keep="last")
        allr.to_csv(led, index=False)
    return df


def summary() -> dict:
    led = config.PAPER / LEDGER
    if not led.exists():
        return {"days": 0, "candidates": 0}
    d = pd.read_csv(led, dtype={"stock_id": str})
    known = d[d["can_short_first"].notna()]
    col = "d5_pick" if "d5_pick" in known else "d5_signal"
    sig = known[known[col].astype(str).str.lower().isin(["true", "1"])]

    def frac(s):
        s = s.dropna().astype(str).str.lower().isin(["true", "1"])
        return float(s.mean()) if len(s) else np.nan
    return {"days": int(d["date"].nunique()), "candidates": int(len(d)),
            "with_status": int(len(known)),
            "can_short_first_ratio": frac(known["can_short_first"]),
            "d5_signals": int(len(sig)), "d5_can_short_first_ratio": frac(sig["can_short_first"]),
            "locked_close_ratio": frac(d["locked_close"])}
