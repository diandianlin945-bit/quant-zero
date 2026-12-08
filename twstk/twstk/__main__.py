"""python -m twstk <command>

  check     show which credential files/keys were found (names only) and status
  history   step 1 (resumable)
  rerun     step 2 (needs the original core.py/ml.py in ~/twstk/private)
  daily     daily official update + paper ledger + Telegram   [--date YYYY-MM-DD] [--no-wait]
  record    morning odd-lot recorder (simulation login, quotes only)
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
    ap.add_argument("cmd", choices=["check", "history", "rerun", "daily", "record", "status", "test-tg"])
    ap.add_argument("--date")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)

    from . import config, creds, guard, jobs, notify, paper

    config.ensure_dirs()
    try:
        if a.cmd == "check":
            info = creds.describe()
            info["stop_flag"] = guard.stopped()
            info["home"] = str(config.HOME)
            from . import history
            info["history_finished"] = history.finished()
            info["step2_ok"] = jobs.step2_ok()
            info["private_f1_files"] = sorted(p.name for p in config.PRIVATE.glob("*.py"))
            print(json.dumps(info, ensure_ascii=False, indent=1, default=str))
        elif a.cmd == "history":
            jobs.job_history()
        elif a.cmd == "rerun":
            jobs.job_rerun()
        elif a.cmd == "daily":
            jobs.job_daily(pd.Timestamp(a.date) if a.date else None, wait=not a.no_wait)
        elif a.cmd == "record":
            jobs.job_record()
        elif a.cmd == "status":
            print(json.dumps(paper.summary(paper.load()), ensure_ascii=False, indent=1, default=str))
        elif a.cmd == "test-tg":
            print("sent" if notify.send("twstk 測試訊息（紙上前推設定中）") else "not sent")
    except guard.StopCondition as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
