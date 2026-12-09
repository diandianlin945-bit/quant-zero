import numpy as np
import pandas as pd

from twstk import revenue


def test_known_date_is_first_trading_day_on_or_after_the_11th():
    tdays = pd.bdate_range("2024-01-01", "2024-12-31")
    # January revenue -> 2024-02-11 is a Sunday -> Monday 2024-02-12
    assert revenue.signal_date(pd.Timestamp("2024-01-01"), tdays) == pd.Timestamp("2024-02-12")
    # May revenue -> 2024-06-11 is a Tuesday -> that day
    assert revenue.signal_date(pd.Timestamp("2024-05-01"), tdays) == pd.Timestamp("2024-06-11")
    # holiday on the 11th -> next trading day
    t2 = tdays.drop(pd.Timestamp("2024-06-11"))
    assert revenue.signal_date(pd.Timestamp("2024-05-01"), t2) == pd.Timestamp("2024-06-12")
    assert revenue.signal_date(pd.Timestamp("2024-12-01"), tdays) is None


def test_scores_follow_the_registered_definitions():
    months = pd.date_range("2013-01-01", periods=40, freq="MS")
    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0.01, 0.05, len(months))))
    w = pd.DataFrame({"1101": base, "1102": base * 1.0}, index=months)
    w.loc[months[39], "1102"] = w.loc[months[38], "1102"] * 3          # a big jump in the last month
    sc = revenue.scores(w)
    yoy = w / w.shift(12) - 1
    m = months[39]
    past = yoy["1101"].loc[months[27]:months[38]]
    assert len(past) == 12
    exp = (yoy.loc[m, "1101"] - past.mean()) / past.std()
    assert abs(sc["surprise"].loc[m, "1101"] - exp) < 1e-12
    assert np.isnan(sc["surprise"].loc[months[22], "1101"])                 # needs 12 past YoY values
    assert sc["surprise"].loc[m, "1102"] > sc["surprise"].loc[m, "1101"]
    # G1c: 36-month high and YoY > 20%
    assert sc["g1c"].loc[m, "1102"] == yoy.loc[m, "1102"] and yoy.loc[m, "1102"] > 0.2
    assert np.isnan(sc["g1c"].loc[months[30], "1102"])                       # fewer than 36 months


def test_to_daily_places_scores_on_the_known_date():
    tdays = pd.bdate_range("2024-01-01", "2024-04-30")
    ms = pd.DataFrame({"1101": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
    d = revenue.to_daily(ms, tdays, ["1101", "1102"])
    assert d.loc["2024-02-12", "1101"] == 1.0 and d.loc["2024-03-11", "1101"] == 2.0
    assert d["1101"].notna().sum() == 2 and d["1102"].isna().all()
