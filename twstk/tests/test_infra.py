import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twstk import config, creds, daily_official, finmind, guard, sim, sj_recorder, stats
from conftest import make_panel

PKG = Path(__file__).resolve().parents[1] / "twstk"


def test_no_order_or_ca_calls_anywhere():
    """No module may call order or CA functions (only the guard list names them)."""
    bad = re.compile(r"\.(place_order|update_order|cancel_order|place_comboorder|activate_ca)\s*\(")
    for f in PKG.glob("*.py"):
        assert not bad.search(f.read_text(encoding="utf-8")), f.name


def test_rate_limiter_blocks_after_budget(tmp_path):
    now = [1_000_000.0]
    slept = []

    def clock():
        return now[0]

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = finmind.RateLimiter(3, path=tmp_path / "c.json", clock=clock, sleep=sleep)
    for _ in range(3):
        lim.acquire()
    assert not slept
    lim.acquire()                       # 4th call must wait for the hour window
    assert sum(slept) >= 600


def test_halt_writes_flag_and_raises():
    with pytest.raises(guard.StopCondition):
        guard.halt("test reason")
    assert "test reason" in guard.stopped()


def test_env_parsing_never_needs_values(tmp_path, monkeypatch):
    f = tmp_path / "sj.env"
    f.write_text("export SJ_API_KEY='aaa'\nSJ_SECRET_KEY=\"bbb\"\n# c\n")
    monkeypatch.setattr(config, "SINOPAC_ENV", f)
    assert creds.sinopac_keys() == ("aaa", "bbb")
    d = creds.describe()
    assert d["sinopac"]["keys"] == ["SJ_API_KEY", "SJ_SECRET_KEY"]
    assert "aaa" not in json.dumps(d)


def test_parse_twse_tables_and_signs():
    j = {"stat": "OK", "tables": [
        {"title": "指數", "fields": ["指數", "收盤指數"], "data": [["x", "1"]]},
        {"title": "每日收盤行情", "fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價",
                                        "最高價", "最低價", "收盤價", "漲跌(+/-)", "漲跌價差", "最後揭示買價"],
         "data": [["2330", "台積電", "30,000,000", "40,000", "31,500,000,000", "1,040.00", "1,055.00", "1,035.00",
                   "1,050.00", "<p style= color:red>+</p>", "15.00", "1,045.00"],
                  ["1101", "台泥", "1,000", "10", "30,000", "--", "--", "--", "--", "<p> </p>", "0.00", "--"],
                  ["2317", "鴻海", "1,000", "10", "200,000", "200.00", "201.00", "199.00", "199.50",
                   "<p style= color:green>-</p>", "1.50", "--"],
                  ["2412", "中華電", "1,000", "10", "120,000", "121.00", "121.00", "120.00", "120.00", "<p>X</p>", "0.00", "--"]]}]}
    df = daily_official.parse_twse(j, pd.Timestamp("2026-12-08"))
    d = df.set_index("stock_id")
    assert d.at["2330", "close"] == 1050 and d.at["2330", "change"] == 15 and d.at["2330", "amount"] == 31_500_000_000
    assert d.at["2317", "change"] == -1.5
    assert bool(d.at["2412", "x_mark"]) and np.isnan(d.at["2412", "change"])
    assert np.isnan(d.at["1101", "close"])


def test_parse_tpex_new_layout():
    j = {"tables": [{"fields": ["代號", "名稱", "收盤 ", "漲跌", "開盤 ", "最高 ", "最低", "均價 ", "成交股數  ",
                                "成交金額(元)", "成交筆數 ", "最後買價", "最後買量(千股)", "最後賣價", "最後賣量(千股)",
                                "發行股數 ", "次日參考價 ", "次日漲停價", "次日跌停價"],
                     "data": [["6488", "環球晶", "400.00", "-5.00", "405.00", "406.00", "398.00", "401.0",
                               "1,234,000", "494,834,000", "2,000", "399.5", "1", "400.0", "2", "1", "400.00",
                               "440.00", "360.00"],
                              ["8299", "群聯", "500.00", "除息", "500.00", "505.00", "495.00", "500",
                               "100,000", "50,000,000", "100", "", "", "", "", "", "500.00", "550", "450"]]}]}
    df = daily_official.parse_tpex(j, pd.Timestamp("2026-12-08")).set_index("stock_id")
    assert df.at["6488", "change"] == -5 and df.at["6488", "volume"] == 1_234_000
    assert bool(df.at["8299", "x_mark"])


def test_recorder_summary(tmp_path):
    p = tmp_path / "q.jsonl"
    recs = [
        {"k": "tick", "code": "2330", "odd": False, "dt": "2026-12-09 08:59:50", "close": "1040", "sim": True},
        {"k": "tick", "code": "2330", "odd": False, "dt": "2026-12-09 09:00:01", "close": "1045", "sim": False},
        {"k": "bidask", "code": "2330", "odd": True, "dt": "2026-12-09 09:09:00", "bid": ["1040", "0"],
         "ask": ["1050", "0"], "sim": False},
        {"k": "tick", "code": "2330", "odd": True, "dt": "2026-12-09 09:10:00.1", "close": "1046", "sim": False},
        {"k": "bidask", "code": "2330", "odd": True, "dt": "2026-12-09 09:10:00.2", "bid": ["1045", "0"],
         "ask": ["1047", "0"], "sim": False},
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs))
    s = sj_recorder.summarize(p).loc["2330"]
    assert s["reg_open"] == 1045 and s["odd_price"] == 1046 and s["odd_time"].startswith("09:10")
    assert abs(s["odd_spread_bps"] - 2 / 1046 * 1e4) < 1e-6
    assert abs(s["odd_pre_spread_bps"] - 10 / 1045 * 1e4) < 1e-6


def test_simulator_and_stats_consistency():
    from twstk import corpactions
    panel = make_panel(n_stocks=60, n_days=40)
    adj = corpactions.adjust(panel, pd.DataFrame(columns=corpactions.EVENT_COLS))
    days = sorted(adj["date"].unique())[20:30]
    rng = np.random.default_rng(1)
    sc = pd.DataFrame([{"date": d, "stock_id": s, "score": rng.random()}
                       for d in days for s in adj["stock_id"].unique()])
    tr = sim.simulate(adj, sc)
    closed = tr[tr["status"] == "closed"]
    assert len(closed) == 5 * len(days)
    assert (closed.groupby("signal_date").size() == 5).all()
    st = stats.period_stats(tr, None, None)
    assert st["trades"] == len(closed)
    assert np.isfinite(st["t_trade"]) and np.isfinite(st["max_drawdown"])
    assert stats.t_newey_west(pd.Series([0.01, 0.02, 0.0, 0.01, 0.03, 0.02, 0.01, 0.0, 0.02, 0.01])) > 0
    v = stats.compare_to_reference({"research": {"net_bps": 90.0, "t_trade": 4.0},
                                    "holdout": {"net_bps": 70.0, "t_trade": 1.8}})
    assert not v["ok"]                                   # no reference file -> never auto-continue
    (config.PRIVATE / "reference.json").write_text(json.dumps(
        {"research": {"net_bps": 100.0, "t": 4.0}, "holdout": {"net_bps": 80.0, "t": 2.0}}))
    assert stats.compare_to_reference({"research": {"net_bps": 90.0, "t_trade": 4.0},
                                       "holdout": {"net_bps": 70.0, "t_trade": 1.8}})["ok"]
    assert not stats.compare_to_reference({"research": {"net_bps": 40.0, "t_trade": 4.0},
                                           "holdout": {"net_bps": 70.0, "t_trade": 1.8}})["ok"]
    assert not stats.compare_to_reference({"research": {"net_bps": 90.0, "t_trade": 4.0},
                                           "holdout": {"net_bps": -1.0, "t_trade": -0.1}})["ok"]
