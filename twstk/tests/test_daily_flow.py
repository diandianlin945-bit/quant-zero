"""End-to-end plumbing of the daily job with no network.

The F1 core here is a TEST-ONLY stand-in (FakeCore) with the same attribute
names as the original core.py; scoring is stubbed. The run with the real
core.py/ml.py is in test_f1_bridge.py (needs the private code).
"""
import json

import numpy as np
import pandas as pd

from twstk import config, corpactions, daytrade, f1_bridge, jobs, notify, paper, store
from conftest import make_panel


class FakeCore:
    def __init__(self, raw):
        w = {k: raw.pivot(index="date", columns="stock_id", values=k).sort_index()
             for k in ("open", "high", "low", "close")}
        self.c = w["close"]
        self.adj = self.c.copy()
        self.ao = w["open"]
        self.rcc = self.adj.pct_change(fill_method=None)
        self.rco = w["open"] / self.c.shift(1) - 1
        self.bad = self.c.isna() & False
        self.elig = self.c.notna()
        self.eligD = self.elig & (self.c <= 50)
        self.gap1 = self.rco.shift(-1)

    @staticmethod
    def topn(score, mask, n=5, largest=True):
        return score.where(mask).rank(axis=1, ascending=not largest, method="first") <= n


def _fake_score(core, feats, names, model, T):
    ids = sorted(core.elig.columns[core.elig.loc[T]])
    df = pd.DataFrame({"stock_id": ids, "score": [-int(i) for i in ids]})
    df["top"] = df["score"].rank(ascending=False, method="first") <= 5
    return df


def _limit_up_stock(panel, sid, day_idx):
    """Make `sid` a ~20-dollar stock that closes limit-up on trading day `day_idx`."""
    p = panel.copy()
    m = p["stock_id"] == sid
    for k in ("open", "high", "low", "close"):
        p.loc[m, k] = (p.loc[m, k] * 0.4).round(2)
    days = sorted(p["date"].unique())
    d0, d1 = days[day_idx - 1], days[day_idx]
    prev = float(p.loc[m & (p["date"] == d0), "close"].iloc[0])
    lu = round(prev * 1.1, 2)
    p.loc[m & (p["date"] == d1), ["high", "close"]] = lu
    p.loc[m & (p["date"] == d1), "change"] = round(lu - prev, 2)
    nxt = days[day_idx + 1]
    p.loc[m & (p["date"] == nxt), "change"] = (p.loc[m & (p["date"] == nxt), "close"] - lu).round(2)
    return p, d1, nxt


def test_daily_job_end_to_end(monkeypatch):
    panel = make_panel(n_stocks=60, n_days=40, start="2026-10-26")
    panel, lu_day, short_day = _limit_up_stock(panel, "1110", 28)
    days = store.trading_days(panel)
    hist, live = panel[panel["date"] <= days[24]], panel[panel["date"] > days[24]]
    for sid, g in hist.groupby("stock_id"):
        store.save_price(sid, g.reset_index(drop=True))
    pd.DataFrame({"stock_id": panel["stock_id"].unique(), "name": "n", "market": "twse",
                  "industry": "", "delist_date": pd.NaT}).to_parquet(config.STATE / "universe.parquet")
    (config.STATE / "history_progress.json").write_text(json.dumps(
        {"done": {}, "events_bulk": {}, "finished": True, "end": f"{days[24]:%Y-%m-%d}"}))
    (config.STATE / jobs.STEP2_OK).write_text("{}")
    pd.DataFrame([{"code": "1110", "name": "x", "day_trade": "Yes", "limit_up": None, "update_date": "d"}]) \
        .to_parquet(daytrade.contracts_path(short_day))

    sent = []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(jobs, "_fm", lambda: None)
    monkeypatch.setattr(jobs.daily_official, "refresh_universe", lambda fm: None)
    monkeypatch.setattr(jobs.daily_official, "retry_pending", lambda fm: [])
    monkeypatch.setattr(jobs.history, "catch_up", lambda fm, d: 0)
    monkeypatch.setattr(jobs.guard, "in_quiet_window", lambda *a: False)
    monkeypatch.setattr(f1_bridge, "load_model", lambda y: {"year": y})
    monkeypatch.setattr(f1_bridge, "score", _fake_score)

    def fake_recent_core(day):
        raw = store.load_raw_panel(since=day - pd.Timedelta(days=620))
        ev = pd.DataFrame(columns=corpactions.EVENT_COLS)
        return raw, ev, FakeCore(raw), None, None
    monkeypatch.setattr(jobs, "_recent_core", fake_recent_core)

    def fake_ingest(day, fm, s=None, prev_closes=None):
        d = live[live["date"] == day]
        if d.empty:
            return None
        store.save_daily(day, d)
        return d
    monkeypatch.setattr(jobs.daily_official, "ingest", fake_ingest)

    run_days = [d for d in days if d > days[24]][:12]
    for d in run_days:
        jobs.job_daily(d, wait=False)

    L = paper.load()
    assert L["signal_date"].nunique() == 12
    first = L[L["signal_date"] == f"{run_days[0]:%Y-%m-%d}"]
    assert set(first["stock_id"]) == {"1101", "1102", "1103", "1104", "1105"}
    assert (first["status"] == "closed").all()
    assert (first["entry_date"] == f"{run_days[1]:%Y-%m-%d}").all()
    assert (first["exit_date"] == f"{run_days[6]:%Y-%m-%d}").all()
    assert np.isfinite(first["mkt_gross_open"].astype(float)).all()
    assert np.isfinite(first["net_open_bps"].astype(float)).all()
    assert any("下個交易日名單" in t for t in sent)
    assert (config.STATE / "last_settled.txt").read_text() == f"{run_days[-1]:%Y-%m-%d}"

    # step 5: the limit-up stock is a candidate the next day, and it could be sold first
    dt = pd.read_csv(config.PAPER / "daytrade.csv", dtype={"stock_id": str})
    row = dt[(dt["stock_id"] == "1110") & (dt["date"] == f"{short_day:%Y-%m-%d}")]
    assert len(row) == 1
    r = row.iloc[0]
    assert r["signal_date"] == f"{lu_day:%Y-%m-%d}"
    assert bool(r["can_short_first"]) and bool(r["d5_signal"]) and bool(r["d5_pick"])
    s = daytrade.summary()
    assert s["candidates"] >= 1 and s["d5_can_short_first_ratio"] == 1.0
