"""兩個簡單打法與損益計算（規格第 5 節）。
約定：在時刻 t（某根 K 線收盤）決定部位 p[t]，持有到下一根 K 線收盤。
net[t] = p[t]×下一根報酬 − p[t]×下一根收盤時結算的資金費率 − 手續費×|p[t] − p[t-1]|"""
import numpy as np
import pandas as pd

from config import FEE


def base_positions(sig):
    trend = np.sign(sig["r72"])           # 過去 72 小時漲做多、跌做空
    rev = -np.sign(sig["r24"])            # 過去 24 小時漲做空、跌做多
    return pd.DataFrame({"trend": trend, "rev": rev, "half": 0.5 * (trend + rev),
                         "bh": 1.0}, index=sig.index).fillna(0.0)


def net_pnl(pos, d):
    ret_next = d["ret"].shift(-1)
    fund_next = d["fund"].shift(-1)
    turn = pos.diff().abs()
    turn.iloc[0] = abs(pos.iloc[0])
    return pos * ret_next - pos * fund_next - FEE * turn


def switch_position(states, table, base):
    """依狀態對照表切換：table[狀態] ∈ {'trend','rev','flat'}。"""
    p = pd.Series(0.0, index=base.index)
    s = states.reindex(base.index).fillna(-1).astype(int)
    for k, choice in table.items():
        if choice in ("trend", "rev"):
            m = (s == int(k)).values
            p[m] = base[choice].values[m]
    return p
