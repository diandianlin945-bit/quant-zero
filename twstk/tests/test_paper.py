import numpy as np
import pandas as pd

from twstk import config, corpactions, paper, store
from conftest import make_panel


def _settle_all(L, panel, ev, days, odd_by_day=None):
    tdays = store.trading_days(panel)
    for d in days:
        rows = panel[panel["date"] == d]
        prev = panel[(panel["date"] < d) & panel["close"].notna()].groupby("stock_id")["close"].last()
        odd = (odd_by_day or {}).get(d)
        L = paper.settle_day(L, d, tdays, rows, prev, ev, odd)
    return L


def test_entry_exit_dates_and_pnl():
    panel = make_panel()
    tdays = store.trading_days(panel)
    T = tdays[5]
    picks = pd.DataFrame({"stock_id": ["1101", "1102", "1103", "1104", "1105"], "name": "x",
                          "score": [5, 4, 3, 2, 1], "close": 50.0})
    L = paper.add_signals(paper.load(), T, picks)
    L = paper.add_signals(L, T, picks)            # idempotent
    assert len(L) == 5 and (L["shares"] == 200).all()
    ev = pd.DataFrame(columns=corpactions.EVENT_COLS)
    L = _settle_all(L, panel, ev, tdays[6:15])
    E, X = tdays[6], tdays[11]
    assert (L["entry_date"] == f"{E:%Y-%m-%d}").all()
    assert (L["exit_date"] == f"{X:%Y-%m-%d}").all()
    assert (L["status"] == "closed").all()
    r = L.iloc[0]
    po = panel.set_index(["date", "stock_id"])
    g = po.at[(X, "1101"), "open"] / po.at[(E, "1101"), "open"] - 1
    assert abs(r["gross_open"] - g) < 1e-12
    assert abs(r["net_open_bps"] - (g - config.COST_ROUNDTRIP) * 1e4) < 1e-6
    gc = po.at[(X, "1101"), "close"] / po.at[(E, "1101"), "close"] - 1
    assert abs(r["gross_close"] - gc) < 1e-12
    assert np.isnan(r["gross_odd"])                 # no recorder data -> no odd PnL


def test_gap_skip_and_limit_down_postpone_and_dividend():
    panel = make_panel()
    tdays = store.trading_days(panel)
    T = tdays[5]
    E, X = tdays[6], tdays[11]
    p = panel.set_index(["date", "stock_id"])
    # 1102 gaps up 10% at entry open -> skipped
    prev = p.at[(T, "1102"), "close"]
    p.loc[(E, "1102"), "open"] = round(prev * 1.10, 1)
    # 1103 opens limit-down on exit day -> postponed one day
    refx = p.at[(tdays[10], "1103"), "close"]
    p.loc[(X, "1103"), "open"] = round(refx * 0.9 + 0.04, 1)
    p.loc[(X, "1103"), "change"] = p.at[(X, "1103"), "close"] - refx
    panel = p.reset_index()
    from twstk import rules
    assert rules.exit_blocked(p.at[(X, "1103"), "open"], refx)
    # 1104 goes ex-dividend during the hold (event factor 0.96)
    ev = pd.DataFrame([{"date": tdays[8], "stock_id": "1104", "kind": "TaiwanStockDividendResult",
                        "before": 50.0, "after": 48.0, "factor": 0.96}])
    picks = pd.DataFrame({"stock_id": ["1101", "1102", "1103", "1104", "1105"], "name": "x",
                          "score": [5, 4, 3, 2, 1], "close": 50.0})
    odd = pd.DataFrame({"odd_price": [50.1], "odd_time": ["09:10:00"], "odd_bid": [50.0], "odd_ask": [50.2],
                        "odd_spread_bps": [39.9]}, index=pd.Index(["1101"], name="stock_id"))
    L = paper.add_signals(paper.load(), T, picks)
    L = _settle_all(L, panel, ev, tdays[6:15], {E: odd, X: odd})
    s = L.set_index("stock_id")
    assert s.at["1102", "status"] == "skipped" and s.at["1102", "skip_reason"] == "open_gap_ge_9.5pct"
    assert s.at["1103", "exit_date"] == f"{tdays[12]:%Y-%m-%d}" and int(s.at["1103", "postponed"]) == 1
    assert abs(s.at["1104", "hold_factor"] - 0.96) < 1e-12
    g = p.at[(X, "1104"), "open"] / (p.at[(E, "1104"), "open"] * 0.96) - 1
    assert abs(s.at["1104", "gross_open"] - g) < 1e-12
    assert abs(s.at["1101", "gross_odd"]) < 1e-12        # 50.1 -> 50.1
    summ = paper.summary(L)
    assert summ["closed"] == 4 and summ["skipped"] == 1
    assert abs(summ["odd_spread_median_bps"] - 39.9) < 1e-9
    paper.save(L)
    assert len(paper.load()) == 5
    assert paper.settled_signal_days(paper.load()) == 1
