"""Install the twstk crontab block (Taiwan times converted to the VPS's local zone).

Only the lines between the twstk markers are ever replaced; every other line
of the existing crontab (e.g. quant9's) is kept byte for byte. A copy of the
crontab before the change is saved under ~/twstk/state/.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

BEGIN, END = "# >>> twstk (managed) >>>", "# <<< twstk (managed) <<<"
TPE = ZoneInfo("Asia/Taipei")
HOME = Path(os.environ.get("TWSTK_HOME", str(Path.home() / "twstk"))).expanduser()
RUN = HOME / "app" / "twstk" / "deploy" / "run.sh"

# (Taiwan HH:MM, weekdays only?, command)
JOBS = [
    ("08:50", True, "record"),
    ("15:30", True, "daily"),
]
HOURLY = "history"   # every hour at :05 until finished (exits immediately afterwards)


def local_zone():
    return dt.datetime.now().astimezone().tzinfo


def to_local(hhmm: str) -> tuple[int, int, int]:
    """Return (minute, hour, day_shift) in the VPS zone for a Taiwan time on a weekday."""
    h, m = map(int, hhmm.split(":"))
    ref = dt.datetime(2026, 12, 9, h, m, tzinfo=TPE)          # a Wednesday
    loc = ref.astimezone(local_zone())
    return loc.minute, loc.hour, (loc.date() - ref.date()).days


def dow(shift: int) -> str:
    days = [(d + shift) % 7 for d in range(1, 6)]
    return ",".join(str(d) for d in sorted(days))


def block() -> str:
    lines = [BEGIN, f"# Taiwan times; generated {dt.datetime.now(TPE):%Y-%m-%d %H:%M} TPE, VPS zone {time.tzname}"]
    for hhmm, weekdays, cmd in JOBS:
        mi, hr, shift = to_local(hhmm)
        lines.append(f"{mi} {hr} * * {dow(shift) if weekdays else '*'} {RUN} {cmd}   # {hhmm} TPE")
    lines.append(f"5 * * * * {RUN} {HOURLY}")
    lines.append(END)
    return "\n".join(lines) + "\n"


def main() -> int:
    if time.daylight:
        print("WARNING: VPS time zone uses daylight saving; Taiwan times will drift twice a year.")
    cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    old = cur.stdout if cur.returncode == 0 else ""
    (HOME / "state").mkdir(parents=True, exist_ok=True)
    (HOME / "state" / f"crontab.before-twstk.{dt.datetime.now():%Y%m%d%H%M%S}.txt").write_text(old)
    keep, inside = [], False
    for line in old.splitlines(keepends=True):
        if line.strip() == BEGIN:
            inside = True
            continue
        if line.strip() == END:
            inside = False
            continue
        if not inside:
            keep.append(line)
    new = "".join(keep)
    if new and not new.endswith("\n"):
        new += "\n"
    new += block()
    if "--dry-run" in sys.argv:
        print(new)
        return 0
    subprocess.run(["crontab", "-"], input=new, text=True, check=True)
    print(block())
    return 0


if __name__ == "__main__":
    sys.exit(main())
