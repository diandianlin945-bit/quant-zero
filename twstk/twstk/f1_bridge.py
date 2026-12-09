"""Bridge to the original F1 definition (core.py + ml.py from the 第0輪 program backup).

The original files live UNCHANGED in ~/twstk/private/ (never in git: the
repository is public). This module
  1. builds the panel dict P that core.py expects (o,h,l,c,v,adj,raw wide tables),
  2. runs core.py itself (it reads panel.pkl from its working folder),
  3. executes ml.py's own feature block (the lines from `feats={}` to
     `names=list(feats)`) and its own LGBMRegressor(...) call,
  4. repeats ml.py's walk-forward protocol (ranks among eligible stocks, train
     on dates before Jan 1 of year Y minus H+2 days, predict year Y),
  5. evaluates with core.evaluate / core.fwd / core.topn exactly as evalml.py.
Before anything runs, check_rules() verifies that the private files still
contain the exact lines this protocol relies on; any difference -> refuse.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config, corpactions

log = logging.getLogger("twstk")

H = 5                      # F1 = ML top 5, hold 5 days (evalml: ('F1', 5))
CS = 0.0067                # evalml.py: CS=0.0067
TRAIN_START = "2015-01-01"
RESEARCH = ("2017-01-01", "2024-06-30")   # evalml: core.R_START=2017-01-01; core.R_END
HOLDOUT_START = "2024-07-01"
SHARE_EVENTS = {"TaiwanStockCapitalReductionReferencePrice", "TaiwanStockSplitPrice",
                "TaiwanStockParValueChange"}

# Exact source lines this bridge reproduces or relies on.
REQUIRED = {
    "core.py": [
        "elig=(medto>=2e7)&(raw>=5)&c.notna()&~bad",
        "def fwd(hd,delay=5):",
        "ok=(rco.shift(-1-hd-k)>-0.095) if k<delay else rco.shift(-1-hd-k).notna()",
        "gap1=rco.shift(-1)",
        "rk=s.rank(axis=1,ascending=not largest,method='first')",
        "to=(c*v)",
        "medto=to.rolling(20).median()",
    ],
    "ml.py": [
        "feats={}",
        "names=list(feats)",
        "dates=adj.index[(adj.index>=pd.Timestamp('2015-01-01'))&(adj.index<=R_END)]",
        "E=elig.loc[dates]",
        "F=fwd(H).loc[dates]",
        "mask=(E&F.notna()).values",
        "r=feats[nm].loc[dates].where(E).rank(axis=1,pct=True)",
        "y=F.where(E).rank(axis=1,pct=True).values[mask].astype(np.float32)",
        "pm=E.values",
        "cut=np.searchsorted(dates,pd.Timestamp(f'{Y}-01-01'))-(H+2)",
        "tr=di<cut",
        "m.fit(X[tr],y[tr]); pred[te]=m.predict(Xp[te])",
    ],
    "evalml.py": [
        "CS=0.0067",
        "sel=topn(PR,elig&PR.notna())&(gap1<0.095)",
        "F=fwd(H); B=F.where(elig).mean(axis=1)",
        "core.R_START=pd.Timestamp('2017-01-01')",
    ],
}


class F1Missing(RuntimeError):
    pass


class F1Mismatch(RuntimeError):
    pass


def _src(name: str) -> str:
    p = config.PRIVATE / name
    if not p.exists():
        raise F1Missing(f"F1 原始程式尚未放入：{p}（用 deploy/extract_backup.py 從第0輪程式備份拆出）")
    return p.read_text(encoding="utf-8")


def fingerprint() -> dict:
    out = {}
    for n in ("core.py", "ml.py", "evalml.py"):
        p = config.PRIVATE / n
        out[n] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
    return out


def check_rules() -> None:
    for name, lines in REQUIRED.items():
        if name == "evalml.py" and not (config.PRIVATE / name).exists():
            continue
        text = _src(name)
        missing = [ln for ln in lines if ln not in text]
        if missing:
            raise F1Mismatch(f"{name} 與交接版本不同，缺少：{missing[:3]}")


# ----------------------------------------------------------------- panel
def build_P(raw_panel: pd.DataFrame, events: pd.DataFrame, dtype=np.float64) -> Dict[str, pd.DataFrame]:
    """Wide tables in core.py's layout. c/o/h/l and raw are unadjusted (the audit fix
    in 第0輪 uses raw prices for price-level features); adj is the fully adjusted
    close; v is volume adjusted only for share-count events (splits, par value,
    capital reduction), like Yahoo's split-adjusted volume."""
    p = corpactions.adjust(raw_panel, events)
    share_ev = events[events["kind"].isin(SHARE_EVENTS)] if len(events) else events
    p["v_adj"] = p["volume"] / corpactions.adjustment_factors(p, share_ev)
    bad_row = p[["open", "high", "low", "close"]].isna().any(axis=1) | (p["close"] <= 0) | (p["open"] <= 0)
    p = p[~bad_row]
    P = {}
    for k, col in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "v_adj"),
                   ("adj", "adj_close"), ("raw", "close")):
        P[k] = p.pivot(index="date", columns="stock_id", values=col).sort_index().astype(dtype)
    cols = P["c"].columns
    for k in P:
        P[k] = P[k].reindex(columns=cols)
    ok = P["c"].notna().sum(axis=1) >= 500          # panel.py: keep dates where >=500 stocks traded
    for k in P:
        P[k] = P[k][ok]
    return P


def load_core(P: Dict[str, pd.DataFrame], workdir: Optional[Path] = None):
    """Run the private core.py (unchanged) on P. Returns the module."""
    check_rules()
    workdir = Path(workdir or tempfile.mkdtemp(prefix="twstk_core_", dir=str(config.STATE)))
    workdir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(P, workdir / "panel.pkl")
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        spec = importlib.util.spec_from_file_location("core", config.PRIVATE / "core.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["core"] = mod
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd)
        try:
            (workdir / "panel.pkl").unlink()
        except OSError:
            pass
    return mod


def compute_features(core) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    src = _src("ml.py")
    a, b = src.index("feats={}"), src.index("names=list(feats)")
    block = src[a:b] + "names=list(feats)\n"
    ns = dict(vars(core))
    exec(compile(block, str(config.PRIVATE / "ml.py"), "exec"), ns)
    return ns["feats"], ns["names"]


def make_model():
    import lightgbm as lgb
    src = _src("ml.py")
    m = re.search(r"lgb\.LGBMRegressor\(([^()]*)\)", src)
    if not m:
        raise F1Mismatch("ml.py 找不到 LGBMRegressor(...) 參數")
    return eval(f"lgb.LGBMRegressor({m.group(1)})", {"lgb": lgb})


# ----------------------------------------------------------------- training
def _design(core, feats, names, end: Optional[pd.Timestamp] = None):
    adj = core.adj
    end = pd.Timestamp(end) if end is not None else adj.index[-1]
    dates = adj.index[(adj.index >= pd.Timestamp(TRAIN_START)) & (adj.index <= end)]
    E = core.elig.loc[dates]
    F = core.fwd(H).loc[dates]
    mask = (E & F.notna()).values
    pm = E.values
    X = np.empty((mask.sum(), len(names)), dtype=np.float32)
    Xp = np.empty((pm.sum(), len(names)), dtype=np.float32)
    for i, nm in enumerate(names):
        r = feats[nm].loc[dates].where(E).rank(axis=1, pct=True).values
        X[:, i] = r[mask]
        Xp[:, i] = r[pm]
    y = F.where(E).rank(axis=1, pct=True).values[mask].astype(np.float32)
    di = np.repeat(np.arange(len(dates)), mask.sum(axis=1))
    dpi = np.repeat(np.arange(len(dates)), pm.sum(axis=1))
    return dates, X, y, di, Xp, dpi, pm


def walk_forward(core, feats, names, years, end=None, keep_models: bool = False):
    """ml.py's loop for the given years; returns predictions (dates x stocks)
    and, with keep_models, the fitted model of each year."""
    dates, X, y, di, Xp, dpi, pm = _design(core, feats, names, end)
    pred = np.full(pm.sum(), np.nan, dtype=np.float32)
    models = {}
    for Y in years:
        cut = np.searchsorted(dates, pd.Timestamp(f"{Y}-01-01")) - (H + 2)
        tr = di < cut
        te = (dpi >= np.searchsorted(dates, pd.Timestamp(f"{Y}-01-01"))) & \
             (dpi < np.searchsorted(dates, pd.Timestamp(f"{Y + 1}-01-01")))
        if te.sum() == 0:
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(Xp[te])
        if keep_models:
            models[Y] = m
        log.info("walk-forward %s: train %d rows, predict %d", Y, int(tr.sum()), int(te.sum()))
    arr = np.full(pm.shape, np.nan, dtype=np.float32)
    arr[pm] = pred
    PR = pd.DataFrame(arr, index=dates, columns=core.adj.columns)
    return (PR, models) if keep_models else PR


def fit_year(core, feats, names, Y: int):
    """The model ml.py would use for year Y (trained to just before Jan 1 of Y)."""
    dates, X, y, di, _, _, _ = _design(core, feats, names)
    cut = np.searchsorted(dates, pd.Timestamp(f"{Y}-01-01")) - (H + 2)
    tr = di < cut
    m = make_model()
    m.fit(X[tr], y[tr])
    last = dates[max(cut - 1, 0)]
    return m, {"year": Y, "train_rows": int(tr.sum()), "last_train_date": str(last.date())}


def score(core, feats, names, model, T: pd.Timestamp) -> pd.DataFrame:
    """Predictions for signal day T among eligible stocks, plus the F1 top-N choice."""
    T = pd.Timestamp(T)
    if T not in core.adj.index:
        raise ValueError(f"{T.date()} not in panel")
    E = core.elig.loc[[T]]
    cols = E.columns[E.iloc[0].values.astype(bool)]
    X = np.empty((len(cols), len(names)), dtype=np.float32)
    for i, nm in enumerate(names):
        X[:, i] = feats[nm].loc[[T]].where(E).rank(axis=1, pct=True)[cols].values[0]
    pred = model.predict(X) if len(cols) else np.array([])
    PR = pd.DataFrame([np.full(len(E.columns), np.nan)], index=[T], columns=E.columns)
    PR.loc[T, cols] = pred
    top = core.topn(PR, E & PR.notna()).iloc[0]
    out = pd.DataFrame({"stock_id": cols, "score": pred})
    out["top"] = out["stock_id"].map(top).fillna(False).astype(bool)
    return out.sort_values("score", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------- evaluation
def evaluate(core, PR: pd.DataFrame, start: str, end: Optional[str], name: str = "F1") -> dict:
    """evalml.py's F1 evaluation on [start, end], plus yearly net and drawdown."""
    PRr = PR.reindex(core.adj.index)
    F = core.fwd(H)
    B = F.where(core.elig).mean(axis=1)
    sel = core.topn(PRr, core.elig & PRr.notna()) & (core.gap1 < 0.095)
    s0, e0 = core.R_START, core.R_END
    try:
        core.R_START = pd.Timestamp(start)
        core.R_END = pd.Timestamp(end) if end else core.adj.index[-1]
        res = core.evaluate(name, sel, F, H, CS, B)
        idx = (sel.index >= core.R_START) & (sel.index <= core.R_END)
    finally:
        core.R_START, core.R_END = s0, e0
    pick = F.where(sel)[idx]
    n = pick.notna().sum(axis=1)
    net = pick.mean(axis=1) - CS
    yr = net.dropna().groupby(net.dropna().index.year).mean() * 1e4
    full = net.where(n > 0, 0.0) * (n.clip(upper=5) / 5)
    full = full[~F[idx].isna().all(axis=1)]
    eq = (full / H).cumsum()
    res["yearly_net_bps"] = {int(k): round(float(v), 1) for k, v in yr.items()}
    res["max_drawdown_sum"] = round(float((eq - eq.cummax()).min()), 4) if len(eq) else None
    res["period"] = f"{pd.Timestamp(start).date()}~{(pd.Timestamp(end) if end else core.adj.index[-1]).date()}"
    ex = (net - B[idx]).dropna()
    res["_daily_net"] = net
    res["_daily_excess"] = ex
    res["_daily_port"] = full / H          # 5 staggered sleeves: portfolio return booked per signal day
    return res


# ----------------------------------------------------------------- models on disk
def model_path(train_end_year: int) -> Path:
    return config.MODELS / f"f1_train_to_{train_end_year}-12-31.pkl"


def save_model(model, train_end_year: int, meta: Optional[dict] = None) -> Path:
    config.MODELS.mkdir(parents=True, exist_ok=True)
    p = model_path(train_end_year)
    with open(p, "wb") as f:
        pickle.dump(model, f)
    p.with_suffix(".json").write_text(json.dumps({**(meta or {}), "code": fingerprint()}, ensure_ascii=False))
    return p


def load_model(train_end_year: int):
    p = model_path(train_end_year)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)
