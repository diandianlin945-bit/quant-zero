"""Paths and fixed rules.

The F1 rules below are copied from the 2026-12-09 handoff. They are NOT tuning
knobs: when the original core.py / ml.py is installed, f1_bridge checks that it
agrees with these values and refuses to run if it does not.
"""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("TWSTK_HOME", str(Path.home() / "twstk"))).expanduser()

DATA = HOME / "data"
PRICE_DIR = DATA / "price"          # FinMind history, one parquet per stock
EVENT_DIR = DATA / "events"         # corporate-action datasets
DAILY_DIR = DATA / "daily"          # official TWSE/TPEx daily files, one parquet per date
STATE = HOME / "state"
LOGS = HOME / "logs"
MODELS = HOME / "models"
PRIVATE = HOME / "private"          # F1 core.py / ml.py live here, never in git
PAPER = HOME / "paper"
QUOTES = PAPER / "quotes"           # raw intraday recordings (jsonl)
REPORTS = HOME / "reports"
STOP_FLAG = HOME / "STOP"

# Secrets: only file paths here, never values.
FINMIND_ENV = Path(os.environ.get("TWSTK_FINMIND_ENV", str(Path.home() / ".finmind.env"))).expanduser()
SINOPAC_ENV = Path(os.environ.get("TWSTK_SJ_ENV", str(Path.home() / ".sj.env"))).expanduser()
TELEGRAM_ENV = Path(os.environ.get("TWSTK_TG_ENV", str(HOME / "tg.env"))).expanduser()

TZ = "Asia/Taipei"
HISTORY_START = "2014-01-01"

# ---- F1 rules (handoff 2026-12-09; do not change) ----
LIQ_WINDOW = 20                      # days for the median trading value
LIQ_MEDIAN_AMOUNT = 20_000_000       # NTD
MIN_PRICE = 5.0
TOP_N = 5
HOLD_DAYS = 5                        # buy at open of E, sell at open of E+5
SKIP_OPEN_GAP = 0.095                # skip entry when open >= ref * (1 + 9.5%)
COST_ROUNDTRIP = 0.0067
NOTIONAL_PER_NAME = 10_000           # NTD per name for odd-lot share counts

RESEARCH_START, RESEARCH_END = "2017-01-01", "2024-06-30"
HOLDOUT_START = "2024-07-01"
REFERENCE_FILE_NAME = "reference.json"   # research line's numbers; kept in PRIVATE, not in git

# ---- operations ----
FINMIND_MAX_PER_HOUR = 500           # free registered tier is 600/h; keep headroom
FINMIND_STOP_AT_USAGE = 0.95         # pause when user_info shows >=95% of the hour used
QUIET_START, QUIET_END = "08:00", "08:30"   # Taiwan time: do nothing on the VPS
SJ_MODE = os.environ.get("TWSTK_SJ_MODE", "simulation")  # only "simulation" is enabled
SJ_MIN_REMAINING_FRACTION = 0.2      # stop if Shioaji data quota falls below this
RECORD_UNTIL = "09:25"               # recorder stops after this (Taiwan time)
FIRST_ODD_MATCH = "09:10"


def reference():
    """{"research": {"net_bps": .., "t": ..}, "holdout": {...}} or None if not provided."""
    import json
    p = PRIVATE / REFERENCE_FILE_NAME
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ensure_dirs() -> None:
    for p in (DATA, PRICE_DIR, EVENT_DIR, DAILY_DIR, STATE, LOGS, MODELS, PRIVATE,
              PAPER, QUOTES, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
