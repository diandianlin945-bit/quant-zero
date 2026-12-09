"""成本模型與損益計算（規格 1.5），所有實驗共用。

約定（k = 第 k 根 1 小時 K 線）：
- 決定時點 t_k = 第 k 根的可得時間（收盤 + 5 秒）。訊號 p_k 只能用可得時間 <= t_k 的資料。
- 以第 k+1 根開盤價成交，持有到第 k+2 根開盤：r_k = O_{k+2} / O_{k+1} − 1。
- 手續費單邊 0.05%、滑價單邊 0.02%，依部位變動量計（多翻空 = 兩筆成交）。
- 資金費率：結算時點落在 (t_k, t_{k+1}] 的費率，由 p_k 照實收付（做多且費率為正 = 付錢）。
- net_k = p_k·r_k − p_k·funding_k − 成本倍數 × (手續費 + 滑價) × |p_k − p_{k−1}|
- 任何一格缺資料（下兩根 K 線不連續）→ 該格損益為空值，不補。"""
import numpy as np
import pandas as pd

from cm.timeutil import HOUR_MS

FEE = 0.0005
SLIP = 0.0002


def make_bars(klines: pd.DataFrame) -> pd.DataFrame:
    """以決定時點 t（可得時間）為索引的 K 線表。"""
    b = klines.set_index("available_time_ms", drop=False).sort_index()
    b.index.name = "t"
    return b


def interval_returns(bars: pd.DataFrame) -> pd.Series:
    o1, o2 = bars["open"].shift(-1), bars["open"].shift(-2)
    ok = (bars["open_time_ms"].shift(-1) == bars["open_time_ms"] + HOUR_MS) & \
         (bars["open_time_ms"].shift(-2) == bars["open_time_ms"] + 2 * HOUR_MS)
    return (o2 / o1 - 1).where(ok)


def interval_funding(bars: pd.DataFrame, funding: pd.DataFrame) -> pd.Series:
    """每個持有區間 (t_k, t_{k+1}] 內結算的資金費率總和。"""
    t = bars.index.values
    out = np.zeros(len(t))
    e = funding["event_time_ms"].values
    i = np.searchsorted(t, e, side="left")          # t[i-1] < e <= t[i]
    ok = (i >= 1) & (i < len(t))
    np.add.at(out, i[ok] - 1, funding["funding_rate"].values[ok])
    return pd.Series(out, index=bars.index)


def backtest(pos: pd.Series, bars: pd.DataFrame, funding: pd.DataFrame, cost_mult: float = 1.0) -> pd.DataFrame:
    p = pos.reindex(bars.index).fillna(0.0)
    r = interval_returns(bars)
    f = interval_funding(bars, funding)
    turn = p.diff().abs()
    turn.iloc[0] = abs(p.iloc[0])
    gross = p * r
    fund = -p * f
    cost = -cost_mult * (FEE + SLIP) * turn
    net = gross + fund + cost
    return pd.DataFrame({"pos": p, "gross": gross, "funding": fund, "cost": cost, "net": net})
