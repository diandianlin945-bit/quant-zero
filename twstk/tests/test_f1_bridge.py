"""Runs the ORIGINAL core.py/ml.py through the bridge on synthetic data.

The original files are private and not in git; set TWSTK_TEST_PRIVATE to a
folder holding core.py/ml.py/evalml.py (from deploy/extract_backup.py) to run.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twstk import config, corpactions, f1_bridge

PRIV = os.environ.get("TWSTK_TEST_PRIVATE")
pytestmark = pytest.mark.skipif(not PRIV, reason="original F1 code not available (private)")


def synthetic(n_stocks=520, start="2014-06-02", end="2017-12-29", seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days)
    rows = []
    for k in range(n_stocks):
        r = rng.normal(0.0003, 0.02, n).clip(-0.09, 0.09)
        close = 30 * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.005, n).clip(-0.05, 0.05)
        open_ = np.r_[close[0], close[:-1] * (1 + gap[1:])]
        hi = np.maximum(open_, close) * 1.01
        lo = np.minimum(open_, close) * 0.99
        vol = rng.integers(800_000, 3_000_000, n)
        rows.append(pd.DataFrame({"date": days, "stock_id": f"{1101 + k}", "open": open_.round(2),
                                  "high": hi.round(2), "low": lo.round(2), "close": close.round(2),
                                  "volume": vol, "amount": (vol * close).round(), "trades": 100,
                                  "change": np.r_[0, np.diff(close.round(2))], "source": "t"}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def private_code(monkeypatch):
    for f in ("core.py", "ml.py", "evalml.py"):
        if (Path(PRIV) / f).exists():
            shutil.copy(Path(PRIV) / f, config.PRIVATE / f)


def test_bridge_runs_original_code(private_code):
    f1_bridge.check_rules()
    raw = synthetic()
    ev = pd.DataFrame(columns=corpactions.EVENT_COLS)
    P = f1_bridge.build_P(raw, ev)
    assert set(P) == {"o", "h", "l", "c", "v", "adj", "raw"}
    core = f1_bridge.load_core(P)
    assert core.elig.values.sum() > 0
    feats, names = f1_bridge.compute_features(core)
    assert len(names) >= 30
    PR = f1_bridge.walk_forward(core, feats, names, years=[2017])
    assert PR.loc["2017"].notna().sum(axis=1).min() > 400
    res = f1_bridge.evaluate(core, PR, "2017-01-01", "2017-12-31")
    assert res["trades"] > 1000 and np.isfinite(res["net_bps"])
    assert set(res["yearly_net_bps"]) == {2017}
    # the paper model for 2017 equals the walk-forward model for 2017 -> same scores
    model, meta = f1_bridge.fit_year(core, feats, names, 2017)
    T = PR.index[PR.index.year == 2017][10]
    sc = f1_bridge.score(core, feats, names, model, T)
    wf = PR.loc[T].dropna()
    got = sc.set_index("stock_id")["score"].reindex(wf.index)
    assert np.allclose(got.values, wf.values, atol=1e-6)
    assert sc["top"].sum() == 5
    assert set(sc.loc[sc["top"], "stock_id"]) == set(wf.sort_values(ascending=False).index[:5])


def test_mismatch_is_refused(private_code):
    p = config.PRIVATE / "core.py"
    p.write_text(p.read_text().replace("medto>=2e7", "medto>=3e7"))
    with pytest.raises(f1_bridge.F1Mismatch):
        f1_bridge.check_rules()


def _save_history(raw, until):
    import json
    from twstk import store
    for sid, g in raw[raw["date"] <= until].groupby("stock_id"):
        store.save_price(sid, g.reset_index(drop=True))
    pd.DataFrame({"stock_id": raw["stock_id"].unique(), "name": "n", "market": "twse", "industry": "",
                  "delist_date": pd.NaT}).to_parquet(config.STATE / "universe.parquet")
    (config.STATE / "history_progress.json").write_text(json.dumps(
        {"done": {}, "events_bulk": {}, "finished": True, "end": f"{until:%Y-%m-%d}"}))


def _save_revenue(ids, seed=5):
    import json
    from twstk import revenue
    rng = np.random.default_rng(seed)
    months = pd.date_range("2013-01-01", "2017-11-01", freq="MS")
    for sid in ids:
        rev = 1e8 * np.exp(np.cumsum(rng.normal(0.005, 0.08, len(months))))
        pd.DataFrame({"date": months + pd.offsets.MonthBegin(1), "stock_id": sid, "country": "Taiwan",
                      "revenue": rev.round(), "revenue_month": months.month, "revenue_year": months.year}) \
            .to_parquet(revenue.rev_dir() / f"{sid}.parquet", index=False)
    (config.STATE / revenue.PROGRESS).write_text(json.dumps({"done": list(ids), "finished": True}))


def test_steps_2_4_and_daily_with_original_code(private_code, monkeypatch):
    """The whole chain on synthetic data: step 2 -> step 4 -> three paper days."""
    import json
    from twstk import guard, jobs, notify, paper, store
    sent = []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(jobs.os, "nice", lambda n: 0)
    monkeypatch.setattr(f1_bridge, "RESEARCH", ("2017-01-01", "2017-06-30"))
    monkeypatch.setattr(f1_bridge, "HOLDOUT_START", "2017-07-01")
    raw = synthetic()
    tdays = pd.DatetimeIndex(sorted(raw["date"].unique()))
    cut = tdays[-7]
    _save_history(raw, cut)
    (config.PRIVATE / "reference.json").write_text(json.dumps(
        {"research": {"net_bps": 100, "t": 4.0}, "holdout": {"net_bps": 80, "t": 2.0}}))

    # step 2: random data cannot match the reference -> it must stop, after writing the report
    with pytest.raises(guard.StopCondition):
        jobs.run_step2()
    rep = list(config.REPORTS.glob("step2_*.md"))
    assert rep and "研究區" in rep[0].read_text() and "保留區" in rep[0].read_text()
    assert (config.STATE / jobs.STEP2_DONE).exists() and not jobs.step2_ok()
    assert f1_bridge.model_path(2016).exists()                    # paper model = walk-forward model 2017
    assert (config.REPORTS / "f1_daily_research.parquet").exists()
    assert any("第 2 步完成" in t for t in sent)
    config.STOP_FLAG.unlink()

    # step 4
    _save_revenue(raw["stock_id"].unique()[:300])
    jobs.run_step4()
    md = list(config.REPORTS.glob("step4_*.md"))[0].read_text()
    assert "| G1 |" in md and "| G1b |" in md and "| G1c |" in md and "保留區未開" in md
    st = json.loads((config.STATE / jobs.STEP4_DONE).read_text())
    assert set(st["corr_with_f1"]) == {"G1", "G1b", "G1c"}
    assert st["results"]["G1"]["trades"] > 0 and st["results"]["G1b"]["trades"] > st["results"]["G1"]["trades"]

    # daily paper trading with the real core
    (config.STATE / jobs.STEP2_OK).write_text("{}")
    monkeypatch.setattr(jobs, "_fm", lambda: None)
    monkeypatch.setattr(jobs.daily_official, "refresh_universe", lambda fm: None)
    monkeypatch.setattr(jobs.daily_official, "retry_pending", lambda fm: [])
    monkeypatch.setattr(jobs.history, "catch_up", lambda fm, d: 0)
    monkeypatch.setattr(jobs.guard, "in_quiet_window", lambda *a: False)

    def fake_ingest(day, fm, s=None, prev_closes=None):
        d = raw[raw["date"] == day]
        store.save_daily(day, d)
        return d
    monkeypatch.setattr(jobs.daily_official, "ingest", fake_ingest)
    run = [d for d in tdays if d > cut][:3]
    for d in run:
        jobs.job_daily(d, wait=False)
    L = paper.load()
    assert L["signal_date"].nunique() == 3 and (L.groupby("signal_date").size() == 5).all()
    first = L[L["signal_date"] == f"{run[0]:%Y-%m-%d}"]
    assert first["entry_date"].notna().all()
    assert (first["entry_date"] == f"{run[1]:%Y-%m-%d}").sum() + (first["status"] == "skipped").sum() == 5
    # today's names come from the saved model's scores on today's features
    raw2, ev, core, feats, names = jobs._recent_core(run[-1])
    sc = f1_bridge.score(core, feats, names, f1_bridge.load_model(2016), run[-1])
    want = set(sc.loc[sc["top"], "stock_id"])
    assert set(L.loc[L["signal_date"] == f"{run[-1]:%Y-%m-%d}", "stock_id"]) == want
    assert any("下個交易日名單" in t for t in sent)
    # the short daily window gives the same scores as the full-history walk-forward
    PR = pd.read_parquet(config.REPORTS / "f1_pred_h5.parquet")
    for T in (cut, tdays[tdays.get_loc(cut) - 40]):
        raw3, ev3, core3, feats3, names3 = jobs._recent_core(T)
        s3 = f1_bridge.score(core3, feats3, names3, f1_bridge.load_model(2016), T).set_index("stock_id")["score"]
        wf = PR.loc[T].dropna()
        assert np.allclose(s3.reindex(wf.index).values, wf.values, atol=1e-5)
