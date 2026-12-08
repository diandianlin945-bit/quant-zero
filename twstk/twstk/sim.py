"""Vectorised F1 trade simulator on an adjusted panel (used by step 2 and as a
cross-check of the paper ledger). Rules: top-N by score on signal day T among
tradable names; buy at the open of E=T+1; skip if open >= +9.5% over the
reference; sell at the open of E+5; postpone while the exit open is
limit-down or untraded. Returns use adjusted prices (dividends included).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import config, rules


def wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="stock_id", values=col).sort_index()


def tradable_mask(panel: pd.DataFrame) -> pd.DataFrame:
    """Handoff definition: 20-day median trading value >= 20M NTD and price >= 5.
    Uses raw close and raw amount known at T (no look-ahead)."""
    amt = wide(panel, "amount")
    close = wide(panel, "close")
    med = amt.rolling(config.LIQ_WINDOW, min_periods=config.LIQ_WINDOW).median()
    return (med >= config.LIQ_MEDIAN_AMOUNT) & (close >= config.MIN_PRICE)


def simulate(adj_panel: pd.DataFrame, scores: pd.DataFrame, tradable: Optional[pd.DataFrame] = None,
             top_n: int = config.TOP_N, hold: int = config.HOLD_DAYS, max_postpone: int = 20) -> pd.DataFrame:
    """scores: date, stock_id, score (higher = better), for signal dates."""
    p = adj_panel
    a_open, a_close = wide(p, "adj_open"), wide(p, "adj_close")
    r_open, r_close, chg = wide(p, "open"), wide(p, "close"), wide(p, "change")
    ref = (r_close - chg)
    prev_raw = r_close.ffill().shift(1)
    # fallback reference: previous close carried through the adjustment step
    fac = wide(p, "adj_factor")
    ref = ref.fillna(prev_raw * (fac.shift(1) / fac))
    if tradable is None:
        tradable = tradable_mask(p)
    dates = a_open.index
    pos = {d: i for i, d in enumerate(dates)}
    s = scores.copy()
    s["date"] = pd.to_datetime(s["date"])
    out = []
    for T, g in s.groupby("date"):
        if T not in pos or pos[T] + 1 >= len(dates):
            continue
        ok = tradable.loc[T] if T in tradable.index else None
        if ok is not None:
            g = g[g["stock_id"].map(lambda x: bool(ok.get(x, False)))]
        g = g.sort_values("score", ascending=False).head(top_n)
        E = dates[pos[T] + 1]
        for rank, r in enumerate(g.itertuples(index=False), 1):
            sid = r.stock_id
            rec = {"signal_date": T, "stock_id": sid, "rank": rank, "score": r.score, "entry_date": E}
            o_raw, rf = r_open.at[E, sid], ref.at[E, sid]
            if not (o_raw > 0):
                rec["status"] = "skipped_no_trade"
                out.append(rec)
                continue
            if rules.skip_entry(o_raw, rf if rf > 0 else np.nan) and rf > 0:
                rec["status"] = "skipped_gap"
                out.append(rec)
                continue
            xi = pos[E] + hold
            exit_date, postponed = None, 0
            while xi < len(dates) and postponed <= max_postpone:
                X = dates[xi]
                if not rules.exit_blocked(r_open.at[X, sid], ref.at[X, sid]):
                    exit_date = X
                    break
                xi += 1
                postponed += 1
            if exit_date is None:
                rec["status"] = "open"
                out.append(rec)
                continue
            g_ret = a_open.at[exit_date, sid] / a_open.at[E, sid] - 1
            rec.update({"status": "closed", "exit_date": exit_date, "postponed": postponed,
                        "gross": g_ret, "net": g_ret - config.COST_ROUNDTRIP})
            out.append(rec)
    trades = pd.DataFrame(out)
    if len(trades):
        trades["mkt_gross"] = market_returns(a_open, tradable, hold).reindex(trades["signal_date"]).values
    return trades


def market_returns(a_open: pd.DataFrame, tradable: pd.DataFrame, hold: int = config.HOLD_DAYS) -> pd.Series:
    """Equal-weight open(E)->open(E+hold) return of every tradable stock on T."""
    fwd = a_open.shift(-(hold + 1)) / a_open.shift(-1) - 1      # aligned on T
    m = fwd.where(tradable.reindex_like(fwd).fillna(False).astype(bool))
    return m.mean(axis=1)
