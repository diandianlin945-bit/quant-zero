"""Taiwan stock price rules used by both the backtest simulator and the paper ledger."""
from __future__ import annotations

import math

import numpy as np

from . import config

MAX_POSTPONE = 5   # core.fwd(hd, delay=5)

# (upper bound exclusive, tick)
_TICKS = [(10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0), (math.inf, 5.0)]


def tick(price: float) -> float:
    for ub, t in _TICKS:
        if price < ub:
            return t
    return 5.0


def _round_to_tick(x: float, up: bool) -> float:
    t = tick(x)
    q = x / t
    q = math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)
    return round(q * t, 2)


def limit_up(ref: float, pct: float = 0.10) -> float:
    return _round_to_tick(ref * (1 + pct), up=False)


def limit_down(ref: float, pct: float = 0.10) -> float:
    return _round_to_tick(ref * (1 - pct), up=True)


def skip_entry(open_: float, ref: float) -> bool:
    """F1: skip when the entry-day open is >= +9.5% over the reference price."""
    if not (open_ > 0 and ref > 0):
        return True
    return open_ / ref - 1 >= config.SKIP_OPEN_GAP - 1e-9   # tolerance: 109.5/100-1 is 0.0949999...


def exit_blocked(open_: float, ref: float, postponed: int = 0) -> bool:
    """F1 (core.fwd): sell at the exit-day open unless the open gap is <= -9.5%
    (treated as limit-down) or there is no trade; then try the next day, up to
    MAX_POSTPONE times; after that sell at the next traded open whatever it is."""
    if not (open_ > 0) or np.isnan(open_):
        return True
    if postponed >= MAX_POSTPONE:
        return False
    if not (ref > 0):
        return False
    return open_ / ref - 1 <= -config.SKIP_OPEN_GAP + 1e-9


def odd_lot_shares(close: float, notional: float = config.NOTIONAL_PER_NAME) -> int:
    return int(notional // close) if close and close > 0 else 0
