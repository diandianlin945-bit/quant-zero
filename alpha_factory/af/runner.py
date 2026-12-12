"""把一個候選從分數一路跑到「每日扣成本報酬」。回測與影子盤都用 af.sim.Engine。"""
import numpy as np
import pandas as pd

from af.data import DAY_MS, BAR_MS
from af.candidates import build_targets
from af.signals import FUNCS
from af.sim import run


def daily(eng, P, decision_rows=None):
    """Engine 的逐步紀錄 → 每日報酬表（索引 = 日序號）。
    價格損益與資金費算在「那根 K 線所屬的日子」（b[k]−1 毫秒那天）；手續費、滑價算在成交當天（b[k]）。"""
    r = np.array(eng.rows, dtype=float)
    if len(r) == 0:
        return pd.DataFrame(columns=["gross", "funding", "fee", "slip", "net", "net2", "rebal"])
    k = r[:, 0].astype(int)
    e0 = r[:, 1]
    d_hold = (P.b[k] - 1) // DAY_MS
    d_exec = P.b[k] // DAY_MS
    df = pd.DataFrame({"gross": pd.Series(r[:, 2] / e0).groupby(d_hold).sum(),
                       "funding": pd.Series(r[:, 3] / e0).groupby(d_hold).sum()})
    c = pd.DataFrame({"fee": pd.Series(r[:, 4] / e0).groupby(d_exec).sum(),
                      "slip": pd.Series(r[:, 5] / e0).groupby(d_exec).sum()})
    df = df.join(c, how="outer").fillna(0.0)
    if decision_rows is not None:
        ex = np.zeros(len(k), dtype=bool)
        ex[:] = decision_rows[k - 1]
        df["rebal"] = pd.Series(ex.astype(float)).groupby(d_exec).sum().reindex(df.index).fillna(0.0)
    df["net"] = df.gross + df.funding + df.fee + df.slip
    df["net2"] = df.gross + df.funding + 2 * (df.fee + df.slip)
    return df


def score_of(P, cand):
    return FUNCS[cand.fn](P, cand.L_days)


def run_candidate(P, cand, U, S, k0, k1, capital, fee, price_field="open", score=None):
    sc = score_of(P, cand) if score is None else score
    W, rows = build_targets(P, cand, sc, U)
    eng = run(P, W, k0, k1, capital, P.specs, fee, S, price_field=price_field, decision_rows=rows)
    return daily(eng, P, rows), eng
