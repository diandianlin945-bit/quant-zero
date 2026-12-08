"""Statistics for step 2 and the paper reports.

Two t-values are reported because 5-day holds of 5 names overlap:
  t_trade : mean / sd * sqrt(n) over individual trades (simple),
  t_nw    : over per-signal-day averages with Newey-West (lag = hold days).
The research line's reference numbers are compared against whichever the
original core.py uses (shown side by side).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import config


def t_simple(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def t_newey_west(x: pd.Series, lag: int = config.HOLD_DAYS) -> float:
    x = pd.Series(x).dropna().values.astype(float)
    n = len(x)
    if n < lag + 3:
        return np.nan
    u = x - x.mean()
    s = (u @ u) / n
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        s += 2 * w * (u[L:] @ u[:-L]) / n
    se = np.sqrt(s / n)
    return float(x.mean() / se) if se > 0 else np.nan


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return np.nan
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def sleeve_equity(trades: pd.DataFrame) -> pd.Series:
    """Five staggered sleeves; each signal day's cohort uses 1/5 of capital and is
    booked on its exit date (approximation: no mark-to-market inside the hold)."""
    c = trades[trades["status"] == "closed"]
    if c.empty:
        return pd.Series(dtype=float)
    cohort = c.groupby("signal_date").agg(net=("net", "mean"), exit_date=("exit_date", "max"))
    r = cohort.groupby("exit_date")["net"].sum() / config.HOLD_DAYS
    return (1 + r.sort_index()).cumprod()


def period_stats(trades: pd.DataFrame, start: Optional[str], end: Optional[str]) -> Dict[str, float]:
    t = trades.copy()
    t["signal_date"] = pd.to_datetime(t["signal_date"])
    if start:
        t = t[t["signal_date"] >= pd.Timestamp(start)]
    if end:
        t = t[t["signal_date"] <= pd.Timestamp(end)]
    c = t[t["status"] == "closed"]
    net = c["net"]
    by_day = c.groupby("signal_date")["net"].mean()
    out = {
        "signals": int(t["signal_date"].nunique()), "trades": int(len(c)),
        "skipped": int(t["status"].astype(str).str.startswith("skipped").sum()),
        "net_bps": float(net.mean() * 1e4) if len(net) else np.nan,
        "t_trade": t_simple(net), "t_nw": t_newey_west(by_day),
        "win_rate": float((net > 0).mean()) if len(net) else np.nan,
    }
    if "mkt_gross" in c:
        ex = (c["gross"] - c["mkt_gross"]).dropna()
        ex_day = (c.assign(ex=c["gross"] - c["mkt_gross"]).groupby("signal_date")["ex"].mean()).dropna()
        out.update({"excess_bps": float(ex.mean() * 1e4) if len(ex) else np.nan,
                    "excess_t_trade": t_simple(ex), "excess_t_nw": t_newey_west(ex_day)})
    eq = sleeve_equity(t)
    out["max_drawdown"] = max_drawdown(eq)
    out["total_return"] = float(eq.iloc[-1] - 1) if len(eq) else np.nan
    return out


def yearly(trades: pd.DataFrame) -> pd.DataFrame:
    t = trades.copy()
    t["signal_date"] = pd.to_datetime(t["signal_date"])
    rows = []
    for y, g in t.groupby(t["signal_date"].dt.year):
        s = period_stats(g, None, None)
        rows.append({"year": int(y), "trades": s["trades"], "net_bps": s["net_bps"], "t_trade": s["t_trade"],
                     "excess_bps": s.get("excess_bps", np.nan), "sleeve_return": s["total_return"],
                     "max_drawdown": s["max_drawdown"]})
    return pd.DataFrame(rows)


def compare_to_reference(res: Dict[str, Dict[str, float]], t_key: str = "t_trade") -> Dict[str, object]:
    """Stop rule from the handoff: opposite direction or negative net -> stop.
    'Very different' -> stop too (band chosen conservatively; humans decide)."""
    ref = config.reference()
    issues = []
    for k in ("research", "holdout"):
        net = res[k]["net_bps"]
        if not np.isfinite(net) or net <= 0:
            issues.append(f"{k} 淨利 {net:.1f} bps ≤ 0")
    r = res["research"]
    if ref is None:
        issues.append("沒有研究線參考數字（~/twstk/private/reference.json）：只回報，不自動進入第 3 步")
        return {"ok": False, "issues": issues}
    if np.isfinite(r["net_bps"]) and abs(r["net_bps"] - ref["research"]["net_bps"]) > 0.35 * ref["research"]["net_bps"]:
        issues.append(f"研究區淨利 {r['net_bps']:.1f} bps 與參考 {ref['research']['net_bps']:.0f} 差超過 35%")
    if np.isfinite(r.get(t_key, np.nan)) and r[t_key] < 0.5 * ref["research"]["t"]:
        issues.append(f"研究區 t {r[t_key]:.2f} 低於參考 {ref['research']['t']} 的一半")
    return {"ok": not issues, "issues": issues}
