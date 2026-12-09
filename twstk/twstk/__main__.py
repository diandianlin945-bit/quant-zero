"""python -m twstk <command>

  check     show which credential files/keys were found (names only) and status
  hourly    step 1 download -> step 4 revenue download -> step 2 / step 4 tests (once each)
  step2     run step 2 now (needs the original core.py/ml.py in ~/twstk/private)
  step4     run step 4 tests now (after step 2 and the revenue download)
  daily     daily official update + step 5 log + paper ledger + Telegram  [--date YYYY-MM-DD] [--no-wait]
  record    morning recorder (simulation login, quotes and sell-first status only)
  status    ledger summary
  test-tg   send a test Telegram message
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="twstk")
    ap.add_argument("cmd", choices=["check", "hourly", "step2", "step4", "daily", "record", "status", "test-tg"])
    ap.add_argument("--date")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)

    from . import config, creds, daytrade, guard, jobs, notify, paper, revenue

    config.ensure_dirs()
    try:
        if a.cmd == "check":
            info = creds.describe()
            info["stop_flag"] = guard.stopped()
            info["home"] = str(config.HOME)
            from . import history
            info["history_finished"] = history.finished()
            info["revenue_finished"] = revenue.finished()
            info["step2_ok"] = jobs.step2_ok()
            info["reference_file"] = config.reference() is not None
            info["private_f1_files"] = sorted(p.name for p in config.PRIVATE.glob("*.py"))
            print(json.dumps(info, ensure_ascii=False, indent=1, default=str))
        elif a.cmd == "hourly":
            jobs.job_hourly()
        elif a.cmd in ("step2", "step4"):
            guard.setup_logging(a.cmd)
            if guard.stopped():
                print(f"STOP flag present: {guard.stopped()}", file=sys.stderr)
                return 3
            with jobs.job_lock("hourly") as ok:
                if not ok:
                    print("hourly job is running; try later", file=sys.stderr)
                    return 4
                jobs.run_step2() if a.cmd == "step2" else jobs.run_step4()
        elif a.cmd == "daily":
            jobs.job_daily(pd.Timestamp(a.date) if a.date else None, wait=not a.no_wait)
        elif a.cmd == "record":
            jobs.job_record()
        elif a.cmd == "status":
            print(json.dumps({"paper": paper.summary(paper.load()), "daytrade": daytrade.summary()},
                             ensure_ascii=False, indent=1, default=str))
        elif a.cmd == "test-tg":
            print("sent" if notify.send("twstk 測試訊息（紙上前推設定中）") else "not sent")
    except guard.StopCondition as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
