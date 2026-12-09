"""Time helpers. Global rule: every time is UTC, integer milliseconds."""
from __future__ import annotations

import datetime as _dt
import time

MS_PER_DAY = 86_400_000


def now_ms() -> int:
    """Current wall-clock time, UTC epoch milliseconds (integer)."""
    return time.time_ns() // 1_000_000


def utc_date_str(ms: int) -> str:
    """UTC calendar date (YYYY-MM-DD) of an epoch-millisecond timestamp."""
    return _dt.datetime.fromtimestamp(ms / 1000, tz=_dt.timezone.utc).strftime("%Y-%m-%d")


def iso_utc(ms: int | None) -> str:
    """Human readable UTC time, e.g. 2026-12-09T08:15:30.123Z."""
    if ms is None:
        return "-"
    d = _dt.datetime.fromtimestamp(ms / 1000, tz=_dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


def day_bounds_ms(date_str: str) -> tuple[int, int]:
    """[start, end) of a UTC date in epoch milliseconds."""
    d = _dt.datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=_dt.timezone.utc)
    start = int(d.timestamp()) * 1000
    return start, start + MS_PER_DAY


def today_utc() -> str:
    return utc_date_str(now_ms())


def add_days(date_str: str, days: int) -> str:
    d = _dt.datetime.strptime(date_str, "%Y-%m-%d") + _dt.timedelta(days=days)
    return d.strftime("%Y-%m-%d")
