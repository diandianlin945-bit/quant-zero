import numpy as np
import pandas as pd

from twstk import corpactions, rules


def test_ticks_and_limits():
    assert rules.tick(9.99) == 0.01 and rules.tick(10) == 0.05 and rules.tick(499.5) == 0.5
    assert rules.limit_down(100.0) == 90.0
    assert rules.limit_up(100.0) == 110.0
    assert rules.limit_down(10.55) == 9.5      # 9.495 -> next 0.01 tick up = 9.50
    assert rules.limit_up(52.3) == 57.5         # 57.53 -> 0.1 tick down
    assert rules.limit_down(1000) == 900.0


def test_skip_and_exit_rules():
    assert rules.skip_entry(109.5, 100) is True
    assert rules.skip_entry(109.4, 100) is False
    assert rules.exit_blocked(90.0, 100) is True        # gap <= -9.5% -> postpone (core.fwd)
    assert rules.exit_blocked(90.5, 100) is True
    assert rules.exit_blocked(90.6, 100) is False
    assert rules.exit_blocked(90.0, 100, postponed=5) is False   # after 5 postpones: sell anyway
    assert rules.exit_blocked(np.nan, 100, postponed=5) is True  # still no trade
    assert rules.odd_lot_shares(1050) == 9


def test_adjustment_backward_and_detection():
    d = pd.bdate_range("2026-01-05", periods=5)
    panel = pd.DataFrame({"date": d, "stock_id": "2330", "open": [100, 100, 98, 98, 98],
                          "high": 100.0, "low": 98.0, "close": [100, 100, 98, 98, 98],
                          "change": [0, 0, 0, 0, 0], "volume": 1, "amount": 1, "trades": 1, "source": "t"})
    ev = pd.DataFrame([{"date": d[2], "stock_id": "2330", "kind": "TaiwanStockDividendResult",
                        "before": 100.0, "after": 98.0, "factor": 0.98}])
    adj = corpactions.adjust(panel, ev)
    assert np.allclose(adj["adj_close"].values, [98, 98, 98, 98, 98])
    assert np.allclose(adj["adj_factor"].values, [0.98, 0.98, 1, 1, 1])
    assert corpactions.qa_jumps(adj).empty
    # change says reference 98 on ex-date: implied event detected
    implied = corpactions.detect_from_change(panel)
    assert len(implied) == 1 and implied.iloc[0]["date"] == d[2]
    assert abs(implied.iloc[0]["factor"] - 0.98) < 1e-9
    assert corpactions.holding_factor(ev, "2330", d[1], d[3]) == 0.98
    assert corpactions.holding_factor(ev, "2330", d[2], d[4]) == 1.0   # bought on ex-date: no dividend


def test_normalize_events_and_dedupe():
    df = pd.DataFrame({"date": ["2026-07-01", "2026-07-01"], "stock_id": ["1101", "1101"],
                       "before_price": [40.0, 40.0], "after_price": [38.0, 38.0]})
    e = corpactions.normalize_events("TaiwanStockDividendResult", df)
    assert len(corpactions.dedupe(e)) == 1
    assert abs(e["factor"].iloc[0] - 0.95) < 1e-12
