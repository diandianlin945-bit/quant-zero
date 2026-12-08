import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def tmp_home(tmp_path, monkeypatch):
    """Every test gets its own TWSTK_HOME; nothing touches the real ~/twstk."""
    from twstk import config
    monkeypatch.setattr(config, "HOME", tmp_path)
    for name, sub in [("DATA", "data"), ("STATE", "state"), ("LOGS", "logs"), ("MODELS", "models"),
                      ("PRIVATE", "private"), ("PAPER", "paper"), ("REPORTS", "reports")]:
        monkeypatch.setattr(config, name, tmp_path / sub)
    monkeypatch.setattr(config, "PRICE_DIR", tmp_path / "data" / "price")
    monkeypatch.setattr(config, "EVENT_DIR", tmp_path / "data" / "events")
    monkeypatch.setattr(config, "DAILY_DIR", tmp_path / "data" / "daily")
    monkeypatch.setattr(config, "QUOTES", tmp_path / "paper" / "quotes")
    monkeypatch.setattr(config, "STOP_FLAG", tmp_path / "STOP")
    monkeypatch.setattr(config, "TELEGRAM_ENV", tmp_path / "tg.env")
    config.ensure_dirs()
    yield tmp_path


def make_panel(n_stocks=60, n_days=30, start="2026-11-02", seed=0):
    """Synthetic raw panel: flat-ish prices, plenty of liquidity."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    rows = []
    for k in range(n_stocks):
        sid = f"{1101 + k}"
        p = 50.0
        for d in days:
            o = round(p, 1)
            c = round(o * (1 + rng.normal(0, 0.005)), 1)
            rows.append({"date": d, "stock_id": sid, "open": o, "high": max(o, c), "low": min(o, c),
                         "close": c, "volume": 1_000_000, "amount": 50_000_000, "trades": 500,
                         "change": round(c - p, 2), "source": "test"})
            p = c
    return pd.DataFrame(rows)
