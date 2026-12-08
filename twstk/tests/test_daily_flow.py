"""End-to-end plumbing of the daily job with a TEST-ONLY dummy engine and no network."""
import json

import numpy as np
import pandas as pd

from twstk import config, f1_bridge, history, jobs, notify, paper, store
from conftest import make_panel


class DummyEngine:  # test double; production refuses to run without the real F1 code
    def __init__(self):
        pass

    def fit(self, adj, train_end):
        return {"train_end": str(train_end.date())}

    def score(self, model, adj, asof):
        d = adj[adj["date"] == asof]
        return pd.DataFrame({"stock_id": d["stock_id"], "score": -d["stock_id"].astype(int),
                             "tradable": True})


def test_daily_job_end_to_end(monkeypatch):
    panel = make_panel(n_stocks=60, n_days=40, start="2026-10-26")
    days = store.trading_days(panel)
    hist, live = panel[panel["date"] <= days[24]], panel[panel["date"] > days[24]]
    for sid, g in hist.groupby("stock_id"):
        store.save_price(sid, g.reset_index(drop=True))
    pd.DataFrame({"stock_id": panel["stock_id"].unique(), "name": "n", "market": "twse",
                  "industry": "", "delist_date": pd.NaT}).to_parquet(config.STATE / "universe.parquet")
    (config.STATE / "history_progress.json").write_text(json.dumps(
        {"done": {}, "events_bulk": {}, "finished": True, "end": f"{days[24]:%Y-%m-%d}"}))
    (config.STATE / jobs.STEP2_OK).write_text("{}")

    sent = []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(jobs, "_fm", lambda: None)
    monkeypatch.setattr(jobs.daily_official, "refresh_universe", lambda fm: None)
    monkeypatch.setattr(jobs.daily_official, "retry_pending", lambda fm: [])
    monkeypatch.setattr(jobs.history, "catch_up", lambda fm, d: 0)
    monkeypatch.setattr(f1_bridge, "F1Engine", DummyEngine)
    monkeypatch.setattr(jobs.guard, "in_quiet_window", lambda *a: False)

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
    assert any("下個交易日名單" in t for t in sent)
    assert f1_bridge.model_path(2025).exists()
    assert (config.STATE / "last_settled.txt").read_text() == f"{run_days[-1]:%Y-%m-%d}"
