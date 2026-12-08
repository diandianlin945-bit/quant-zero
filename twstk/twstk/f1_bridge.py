"""Bridge to the original F1 definition (core.py + ml.py from the 第0輪 program backup).

The original files are copied UNCHANGED into ~/twstk/private/ (never into git:
the repository is public). This module only converts the twstk panel into the
format the original code expects and calls it. Features, LightGBM parameters,
selection rules and costs come from the original code; check_rules() refuses
to run if they disagree with the handoff values in config.py.

STATUS: waiting for the backup file. Until then every entry point raises
F1Missing with a clear message, so no job can silently use a stand-in model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config

log = logging.getLogger("twstk")


class F1Missing(RuntimeError):
    pass


def _load(name: str):
    p = config.PRIVATE / f"{name}.py"
    if not p.exists():
        raise F1Missing(f"F1 原始程式尚未放入：{p}（需要第0輪程式備份中的 core.py 與 ml.py）")
    if str(config.PRIVATE) not in sys.path:
        sys.path.insert(0, str(config.PRIVATE))
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fingerprint() -> dict:
    """sha256 of the private files, recorded with every result for traceability."""
    out = {}
    for n in ("core", "ml"):
        p = config.PRIVATE / f"{n}.py"
        out[n] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
    return out


class F1Engine:
    """Thin adapter. The method bodies are filled in once core.py/ml.py are read."""

    def __init__(self):
        self.core = _load("core")
        self.ml = _load("ml")
        self.check_rules()

    # -- guards ---------------------------------------------------------
    def check_rules(self) -> None:
        raise F1Missing("F1 adapter 尚未對接原始 core.py/ml.py（待讀過程式備份後完成）")

    # -- interface used by jobs.py --------------------------------------
    def fit(self, adj_panel: pd.DataFrame, train_end: pd.Timestamp):
        """Train on data up to train_end (inclusive) exactly as ml.py does."""
        raise F1Missing("fit() 待對接")

    def score(self, model, adj_panel: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
        """Return stock_id, score, tradable for signal day `asof`."""
        raise F1Missing("score() 待對接")

    def walk_forward_scores(self, adj_panel: pd.DataFrame) -> pd.DataFrame:
        """Yearly retrain, past data only, as in the original backtest."""
        raise F1Missing("walk_forward_scores() 待對接")


# -- model files ------------------------------------------------------------
def model_path(train_end_year: int) -> Path:
    return config.MODELS / f"f1_train_to_{train_end_year}-12-31.pkl"


def save_model(model, train_end_year: int, meta: Optional[dict] = None) -> Path:
    config.MODELS.mkdir(parents=True, exist_ok=True)
    p = model_path(train_end_year)
    with open(p, "wb") as f:
        pickle.dump(model, f)
    (p.with_suffix(".json")).write_text(json.dumps({**(meta or {}), "code": fingerprint()}, ensure_ascii=False))
    return p


def load_model(train_end_year: int):
    p = model_path(train_end_year)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)
