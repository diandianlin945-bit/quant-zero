"""Corporate actions (除權息、減資、分割/面額變更) -> backward adjustment factors.

An event on date d has factor f = reference_price_d / last_close_before_d.
Adjusted price at t = raw price at t * prod(f for events with date > t),
i.e. the most recent prices equal raw prices (Yahoo-style back adjustment).

Sources:
  * FinMind event datasets (history, as the handoff asks),
  * daily official files: reference = close - change (detect_from_change),
    confirmed per stock through FinMind when the exchange marks the row "X".
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config
from .finmind import FinMind, NeedsPaidTier

log = logging.getLogger("twstk")

# dataset -> list of (before_col, after_col) candidates, first match wins
DATASETS: Dict[str, List[Tuple[str, str]]] = {
    "TaiwanStockDividendResult": [("before_price", "after_price")],
    "TaiwanStockCapitalReductionReferencePrice": [
        ("ClosingPriceonTheLastTradingDay", "PostReductionReferencePrice")],
    "TaiwanStockSplitPrice": [("before_price", "after_price")],
    "TaiwanStockParValueChange": [("before_close", "after_ref_close"),
                                  ("before_price", "after_price"),
                                  ("ClosingPriceonTheLastTradingDay", "PostReferencePrice")],
}
EVENT_COLS = ["date", "stock_id", "kind", "before", "after", "factor"]


def normalize_events(dataset: str, df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=EVENT_COLS)
    pair = next(((b, a) for b, a in DATASETS[dataset] if b in df.columns and a in df.columns), None)
    if pair is None:
        log.warning("%s: unknown columns %s", dataset, list(df.columns))
        return pd.DataFrame(columns=EVENT_COLS)
    b, a = pair
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]),
        "stock_id": df["stock_id"].astype(str),
        "kind": dataset,
        "before": pd.to_numeric(df[b], errors="coerce"),
        "after": pd.to_numeric(df[a], errors="coerce"),
    })
    out = out[(out["before"] > 0) & (out["after"] > 0)]
    out["factor"] = out["after"] / out["before"]
    return out[EVENT_COLS]


def fetch_bulk(fm: FinMind, dataset: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """All stocks in one call; None when the free tier needs data_id."""
    try:
        return normalize_events(dataset, fm.get(dataset, start_date=start, end_date=end))
    except NeedsPaidTier as e:
        log.info("bulk %s not on free tier (%s); will go per stock", dataset, e)
        return None


def fetch_one(fm: FinMind, dataset: str, stock_id: str, start: str, end: str) -> pd.DataFrame:
    return normalize_events(dataset, fm.get(dataset, data_id=stock_id, start_date=start, end_date=end))


def load_events() -> pd.DataFrame:
    files = sorted(config.EVENT_DIR.glob("*.parquet"))
    parts = [pd.read_parquet(f) for f in files]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=EVENT_COLS)
    ev = pd.concat(parts, ignore_index=True)
    ev["date"] = pd.to_datetime(ev["date"])
    return dedupe(ev)


def dedupe(ev: pd.DataFrame) -> pd.DataFrame:
    """One factor per stock per date. Same-day events from different datasets
    describe the same reference price, so keep the most specific one."""
    pri = {"TaiwanStockCapitalReductionReferencePrice": 0, "TaiwanStockSplitPrice": 1,
           "TaiwanStockParValueChange": 2, "TaiwanStockDividendResult": 3, "official": 4}
    ev = ev.assign(_p=ev["kind"].map(pri).fillna(9))
    ev = ev.sort_values(["stock_id", "date", "_p"]).drop_duplicates(["stock_id", "date"], keep="first")
    return ev.drop(columns="_p").reset_index(drop=True)


def detect_from_change(panel: pd.DataFrame, tol: float = 0.0005) -> pd.DataFrame:
    """Implied events: reference (close - change) differs from last close."""
    p = panel[["date", "stock_id", "close", "change"]].sort_values(["stock_id", "date"]).copy()
    p["prev_close"] = p.groupby("stock_id")["close"].transform(lambda s: s.ffill().shift(1))
    p["ref"] = p["close"] - p["change"]
    m = p["close"].notna() & p["change"].notna() & p["prev_close"].notna() & (p["ref"] > 0)
    p = p[m]
    rel = (p["ref"] / p["prev_close"]) - 1
    # one tick on a 10 NTD stock is 0.05 -> 0.5%; compare absolute too, to skip rounding noise
    big = (rel.abs() > tol) & ((p["ref"] - p["prev_close"]).abs() > 0.011)
    q = p[big]
    return pd.DataFrame({"date": q["date"], "stock_id": q["stock_id"], "kind": "implied",
                         "before": q["prev_close"], "after": q["ref"],
                         "factor": q["ref"] / q["prev_close"]})[EVENT_COLS].reset_index(drop=True)


def adjustment_factors(panel: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Per panel row: product of factors of events strictly after that row's date."""
    if events.empty:
        return pd.Series(1.0, index=panel.index)
    out = pd.Series(1.0, index=panel.index)
    ev = events.sort_values("date")
    for sid, g in panel.groupby("stock_id", sort=False):
        e = ev[ev["stock_id"] == sid]
        if e.empty:
            continue
        ed = e["date"].values
        # cumulative product of factors from the end: suffix[k] = prod(f[k:])
        f = e["factor"].values.astype(float)
        suffix = np.append(np.cumprod(f[::-1])[::-1], 1.0)
        idx = np.searchsorted(ed, g["date"].values, side="right")  # first event with date > t
        out.loc[g.index] = suffix[idx]
    return out


def adjust(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["adj_factor"] = adjustment_factors(p, events)
    for c in ("open", "high", "low", "close"):
        p[f"adj_{c}"] = p[c] * p["adj_factor"]
    p["adj_volume"] = p["volume"] / p["adj_factor"]
    return p


def qa_jumps(adj_panel: pd.DataFrame) -> pd.DataFrame:
    """Adjusted daily moves beyond the price limit (7% before 2015-06-01, else 10%),
    ignoring each stock's first 5 trading days. Lists suspected missed events."""
    p = adj_panel[["date", "stock_id", "adj_close"]].dropna().sort_values(["stock_id", "date"]).copy()
    p["ret"] = p.groupby("stock_id")["adj_close"].pct_change()
    p["n"] = p.groupby("stock_id").cumcount()
    lim = np.where(p["date"] < pd.Timestamp("2015-06-01"), 0.07, 0.10) + 0.006
    bad = p[(p["n"] >= 5) & (p["ret"].abs() > lim)]
    return bad[["date", "stock_id", "ret"]].reset_index(drop=True)


def compare_sources(dataset_events: pd.DataFrame, implied: pd.DataFrame,
                    window_days: int = 3) -> Dict[str, object]:
    """How many implied events have no dataset event nearby (and vice versa)."""
    def unmatched(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        if a.empty:
            return a
        rows = []
        bg = {k: v["date"].values for k, v in b.groupby("stock_id")}
        for r in a.itertuples(index=False):
            ds = bg.get(r.stock_id)
            if ds is None or not (np.abs((ds - np.datetime64(r.date)) / np.timedelta64(1, "D")) <= window_days).any():
                rows.append(r)
        return pd.DataFrame(rows, columns=a.columns)

    u_impl = unmatched(implied, dataset_events)
    u_data = unmatched(dataset_events, implied)
    return {"dataset_events": len(dataset_events), "implied_events": len(implied),
            "implied_without_dataset": len(u_impl), "dataset_without_implied": len(u_data),
            "implied_without_dataset_rows": u_impl, "dataset_without_implied_rows": u_data}


def holding_factor(events: pd.DataFrame, stock_id: str, entry: pd.Timestamp, exit_: pd.Timestamp) -> float:
    """Product of factors for events in (entry, exit] — used to include dividends in PnL."""
    e = events[(events["stock_id"] == stock_id) & (events["date"] > entry) & (events["date"] <= exit_)]
    return float(np.prod(e["factor"].values)) if len(e) else 1.0

