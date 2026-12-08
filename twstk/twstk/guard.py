"""Stop-and-report mechanism, logging, Taiwan time helpers.

When any handoff stop condition is hit, `halt()` writes ~/twstk/STOP with the
reason, sends a Telegram message and raises. Every job checks the flag first
and does nothing while it exists; a human removes the file to resume.
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

from . import config

TPE = ZoneInfo(config.TZ)


class StopCondition(RuntimeError):
    pass


def now_tpe() -> datetime:
    return datetime.now(TPE)


def _hm(s: str) -> dtime:
    h, m = s.split(":")
    return dtime(int(h), int(m))


def in_quiet_window(ts: datetime | None = None) -> bool:
    t = (ts or now_tpe()).timetz().replace(tzinfo=None)
    return _hm(config.QUIET_START) <= t < _hm(config.QUIET_END)


def wait_out_quiet_window(log: logging.Logger | None = None) -> None:
    """Long-running jobs pause during 08:00-08:30 Taiwan time."""
    if in_quiet_window():
        if log:
            log.info("quiet window 08:00-08:30 TPE: pausing")
        while in_quiet_window():
            time.sleep(30)


def setup_logging(name: str) -> logging.Logger:
    config.ensure_dirs()
    log = logging.getLogger("twstk")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = logging.FileHandler(config.LOGS / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
    return log


def stopped() -> str | None:
    if config.STOP_FLAG.exists():
        return config.STOP_FLAG.read_text(encoding="utf-8")
    return None


def halt(reason: str) -> None:
    """Stop condition hit: persist, notify, raise."""
    from . import notify  # local import to avoid cycles

    config.ensure_dirs()
    stamp = now_tpe().strftime("%Y-%m-%d %H:%M:%S")
    first = not config.STOP_FLAG.exists()
    with open(config.STOP_FLAG, "a", encoding="utf-8") as f:
        f.write(f"{stamp} {reason}\n")
    logging.getLogger("twstk").error("STOP: %s", reason)
    if first:
        notify.send(f"⛔ twstk 已停止，等待人工確認\n原因：{reason}\n（刪除 ~/twstk/STOP 才會恢復）")
    raise StopCondition(reason)
