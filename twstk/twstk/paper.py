"""Paper ledger: signals -> entries -> exits, three entry-price variants.

Timeline for a signal made after the close of day T:
  E = first trading day after T. Entry variants:
      open : official opening price of E
      odd  : first intraday odd-lot match on E (normally 09:10)
      close: official closing price of E
  The F1 skip rule (open >= +9.5% over reference) is decided at E's open and
  applies to all three variants (rows are still filled for analysis).
  X = 5 trading days after E. Exit with the same convention as the entry
  (open->open, odd->odd, close->close). As in core.fwd: if X's open gap is
  <= -9.5% or the stock does not trade, the exit moves to the next trading
  day (all variants together), at most 5 times; then the next traded open.
Dividends/rights during the hold are included through the adjustment factor
of events dated in (E, X]. Net = gross - 0.67% round trip.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from . import config, corpactions, rules

log = logging.getLogger("twstk")

TRADES = "trades.csv"
COLS = [
    "trade_id", "signal_date", "rank", "stock_id", "name", "score", "signal_close", "shares", "status",
    "entry_date", "entry_ref", "entry_open", "entry_gap", "skip_reason",
    "entry_odd_price", "entry_odd_time", "entry_odd_bid", "entry_odd_ask", "entry_odd_spread_bps",
    "entry_odd_pre_spread_bps", "entry_sj_open", "entry_close",
    "exit_date", "exit_ref", "exit_open", "exit_odd_price", "exit_odd_time", "exit_odd_spread_bps",
    "exit_close", "postponed", "hold_factor",
    "gross_open", "gross_odd", "gross_close", "net_open_bps", "net_odd_bps", "net_close_bps",
    "mkt_gross_open",
]
VARIANTS = ("open", "odd", "close")
TEXT_COLS = ["trade_id", "signal_date", "stock_id", "name", "status", "entry_date", "skip_reason",
             "entry_odd_time", "exit_date", "exit_odd_time"]


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLS:
        if c not in df:
            df[c] = np.nan
    df = df[COLS].copy()
    for c in TEXT_COLS:
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    for c in COLS:
        if c not in TEXT_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


# ------------------------------------------------------------------ storage
def path():
    return config.PAPER / TRADES


def load() -> pd.DataFrame:
    p = path()
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(p, dtype={c: str for c in TEXT_COLS})
    return _typed(df)


def save(df: pd.DataFrame) -> None:
    config.PAPER.mkdir(parents=True, exist_ok=True)
    tmp = path().with_suffix(".tmp")
    df[COLS].to_csv(tmp, index=False)
    tmp.replace(path())


def add_signals(ledger: pd.DataFrame, signal_date: pd.Timestamp, picks: pd.DataFrame) -> pd.DataFrame:
    """picks: stock_id, name, score, close (already the top N, best first)."""
    sd = f"{pd.Timestamp(signal_date):%Y-%m-%d}"
    if (ledger["signal_date"] == sd).any():
        log.info("signals for %s already recorded", sd)
        return ledger
    rows = []
    for rank, r in enumerate(picks.itertuples(index=False), 1):
        rows.append({"trade_id": f"{sd}_{r.stock_id}", "signal_date": sd, "rank": rank,
                     "stock_id": str(r.stock_id), "name": getattr(r, "name", ""), "score": float(r.score),
                     "signal_close": float(r.close), "shares": rules.odd_lot_shares(float(r.close)),
                     "status": "pending", "postponed": 0})
    new = _typed(pd.DataFrame(rows, columns=COLS))
    return _typed(pd.concat([ledger, new], ignore_index=True)) if len(ledger) else new


# ------------------------------------------------------------------ settlement
def reference_prices(day_rows: pd.DataFrame, prev_close: pd.Series, events: pd.DataFrame,
                     day: pd.Timestamp) -> pd.Series:
    """Exchange reference price for `day`: close - change, else last close x event factor."""
    d = day_rows.set_index("stock_id")
    ref = (d["close"] - d["change"]).where(d["close"].notna() & d["change"].notna())
    ev = events[events["date"] == day].set_index("stock_id")["factor"] if len(events) else pd.Series(dtype=float)
    fallback = prev_close.reindex(d.index) * ev.reindex(d.index).fillna(1.0)
    return ref.fillna(fallback)


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def settle_day(ledger: pd.DataFrame, day: pd.Timestamp, tdays: pd.DatetimeIndex, day_rows: pd.DataFrame,
               prev_close: pd.Series, events: pd.DataFrame, odd: Optional[pd.DataFrame] = None,
               market_open_ret=None) -> pd.DataFrame:
    """Apply one trading day's prices to the ledger. Idempotent per day."""
    day = pd.Timestamp(day).normalize()
    ds = f"{day:%Y-%m-%d}"
    pos = {d: i for i, d in enumerate(tdays)}
    if day not in pos:
        raise ValueError(f"{ds} is not a trading day")
    rows = day_rows.set_index("stock_id")
    ref = reference_prices(day_rows, prev_close, events, day)
    odd = odd if odd is not None else pd.DataFrame()
    L = _typed(ledger.copy())

    def oddv(sid, col):
        return _f(odd.at[sid, col]) if (len(odd) and sid in odd.index and col in odd.columns) else np.nan

    def oddt(sid):
        return odd.at[sid, "odd_time"] if (len(odd) and sid in odd.index and "odd_time" in odd.columns) else None

    for i in L.index:
        st, sid = L.at[i, "status"], str(L.at[i, "stock_id"])
        # ---- entry
        if st == "pending":
            sig = pd.Timestamp(L.at[i, "signal_date"])
            later = [d for d in tdays if d > sig]
            if not later or later[0] != day:
                continue
            o = _f(rows.at[sid, "open"]) if sid in rows.index else np.nan
            c = _f(rows.at[sid, "close"]) if sid in rows.index else np.nan
            r = _f(ref.get(sid, np.nan))
            L.at[i, "entry_date"] = ds
            L.at[i, "entry_ref"] = r
            L.at[i, "entry_open"] = o
            L.at[i, "entry_close"] = c
            L.at[i, "entry_gap"] = o / r - 1 if (o > 0 and r > 0) else np.nan
            L.at[i, "entry_odd_price"] = oddv(sid, "odd_price")
            L.at[i, "entry_odd_time"] = oddt(sid)
            L.at[i, "entry_odd_bid"] = oddv(sid, "odd_bid")
            L.at[i, "entry_odd_ask"] = oddv(sid, "odd_ask")
            L.at[i, "entry_odd_spread_bps"] = oddv(sid, "odd_spread_bps")
            L.at[i, "entry_odd_pre_spread_bps"] = oddv(sid, "odd_pre_spread_bps")
            L.at[i, "entry_sj_open"] = oddv(sid, "reg_open")
            if not (o > 0):
                L.at[i, "status"], L.at[i, "skip_reason"] = "skipped", "no_trade_on_entry_day"
            elif rules.skip_entry(o, r):
                L.at[i, "status"], L.at[i, "skip_reason"] = "skipped", "open_gap_ge_9.5pct"
            else:
                L.at[i, "status"] = "open"
            continue
        # ---- exit
        if st == "open":
            e = pd.Timestamp(L.at[i, "entry_date"])
            if pos[day] - pos.get(e, -10**9) < config.HOLD_DAYS:
                continue
            o = _f(rows.at[sid, "open"]) if sid in rows.index else np.nan
            r = _f(ref.get(sid, np.nan))
            if rules.exit_blocked(o, r, int(_f(L.at[i, "postponed"]) or 0)):
                L.at[i, "postponed"] = int(_f(L.at[i, "postponed"]) or 0) + 1
                continue
            L.at[i, "exit_date"] = ds
            L.at[i, "exit_ref"] = r
            L.at[i, "exit_open"] = o
            L.at[i, "exit_close"] = _f(rows.at[sid, "close"])
            L.at[i, "exit_odd_price"] = oddv(sid, "odd_price")
            L.at[i, "exit_odd_time"] = oddt(sid)
            L.at[i, "exit_odd_spread_bps"] = oddv(sid, "odd_spread_bps")
            hf = corpactions.holding_factor(events, sid, e, day)
            L.at[i, "hold_factor"] = hf
            for v, (a, b) in {"open": ("entry_open", "exit_open"), "odd": ("entry_odd_price", "exit_odd_price"),
                              "close": ("entry_close", "exit_close")}.items():
                pa, pb = _f(L.at[i, a]), _f(L.at[i, b])
                g = pb / (pa * hf) - 1 if (pa > 0 and pb > 0) else np.nan
                L.at[i, f"gross_{v}"] = g
                L.at[i, f"net_{v}_bps"] = (g - config.COST_ROUNDTRIP) * 1e4 if not np.isnan(g) else np.nan
            if market_open_ret is not None:
                L.at[i, "mkt_gross_open"] = market_open_ret(e, day)
            L.at[i, "status"] = "closed"
    return L


# ------------------------------------------------------------------ summaries
def summary(L: pd.DataFrame) -> dict:
    closed = L[L["status"] == "closed"]
    out = {"signals": int(L["signal_date"].nunique()), "trades": int(len(L)),
           "closed": int(len(closed)), "open": int((L["status"] == "open").sum()),
           "pending": int((L["status"] == "pending").sum()),
           "skipped": int((L["status"] == "skipped").sum())}
    for v in VARIANTS:
        x = pd.to_numeric(closed[f"net_{v}_bps"], errors="coerce").dropna()
        out[f"n_{v}"] = int(len(x))
        out[f"mean_net_{v}_bps"] = float(x.mean()) if len(x) else np.nan
        out[f"t_{v}"] = float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan
    sp = pd.to_numeric(pd.concat([L["entry_odd_spread_bps"], L["exit_odd_spread_bps"]]), errors="coerce").dropna()
    out["odd_spread_median_bps"] = float(sp.median()) if len(sp) else np.nan
    out["odd_spread_n"] = int(len(sp))
    if "mkt_gross_open" in closed:
        ex = (pd.to_numeric(closed["gross_open"], errors="coerce")
              - pd.to_numeric(closed["mkt_gross_open"], errors="coerce")).dropna() * 1e4
        out["mean_excess_open_bps"] = float(ex.mean()) if len(ex) else np.nan
    return out


def settled_signal_days(L: pd.DataFrame) -> int:
    """Signal days whose trades are all finished (closed or skipped)."""
    if L.empty:
        return 0
    done = L.groupby("signal_date")["status"].apply(lambda s: s.isin(["closed", "skipped"]).all())
    return int(done.sum())
