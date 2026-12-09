"""Command line entry point: ``python -m qz_recorder <command> --config config.yaml``."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import sys

from .config import Config, Paths


def _setup_logging(paths: Paths | None, verbose: bool) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if paths is not None:
        paths.ensure()
        fh = logging.handlers.RotatingFileHandler(paths.logs / "recorder.log", maxBytes=5_000_000, backupCount=5,
                                                  encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qz_recorder", description="composite_model data recorder (record only)")
    ap.add_argument("command", choices=["run", "daily-job", "selfcheck", "status", "rebuild-clean",
                                        "test-notify", "show-config"])
    ap.add_argument("--config", "-c", default=None, help="path to config.yaml")
    ap.add_argument("--date", default=None, help="UTC date YYYY-MM-DD (daily-job / rebuild-clean)")
    ap.add_argument("--data-type", default=None, help="limit rebuild-clean to one data type")
    ap.add_argument("--duration", type=float, default=None, help="run: stop after N seconds (testing)")
    ap.add_argument("--env-file", default=None, help="load NAME=value lines (e.g. recorder.env) before running")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    if args.env_file:
        import os
        with open(args.env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip()

    config = Config.load(args.config)
    paths = Paths(config.data_dir)

    if args.command == "show-config":
        print(json.dumps(config.data, indent=2, ensure_ascii=False))
        return 0
    if args.command == "status":
        from .monitor import status_text
        print(status_text(config))
        return 0

    _setup_logging(paths if args.command == "run" else None, args.verbose)

    if args.command == "run":
        from .app import RecorderApp
        asyncio.run(RecorderApp(config).run(duration_s=args.duration))
        return 0
    if args.command == "selfcheck":
        from .monitor import selfcheck
        r = selfcheck(config)
        print(json.dumps({"process": r["process"], "disk_used_percent": r["disk_used_percent"],
                          "problems": [p["text"] for p in r["problems"]]}, ensure_ascii=False, indent=1))
        return 0
    if args.command == "daily-job":
        from .maintenance import daily_job, summary_text
        print(summary_text(daily_job(config, date=args.date)))
        return 0
    if args.command == "rebuild-clean":
        from .maintenance import rebuild_clean
        for r in rebuild_clean(config, args.date, args.data_type):
            print(json.dumps(r, ensure_ascii=False))
        return 0
    if args.command == "test-notify":
        from .notifier import Notifier
        n = Notifier(paths.notifications)
        paths.ensure()
        rec = n.send("info", "測試通知", "這是一則測試訊息。如果你在手機上看到它，通知管道就設定成功了。")
        print(json.dumps(rec["delivered"], ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
