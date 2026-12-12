"""月度選拔前的三項防偷看檢查 —— 規則照地基 v1.1（composite_model/cm/leakcheck.py），只把資料單位從
「單一幣的逐小時」換成「橫截面組合的每日」。判定門檻一個字都不改：

1. 截斷測試：抽 200 個時點 t，只給 t 以前可得的資料重算分數，第 t 列必須與全量計算逐位相同。
2. 延遲測試（v1.1）：所有成交延後 1 小時（用每根 8 小時 K 線開盤後 1 小時的價格成交）。
   只有「未延後的夏普值 > 0」才判定；
   大幅崩壞 = 夏普值下降 > 1.0 且 > 原值一半；反而變好 = 延後版 − 原版 的夏普差，週區塊 95% 區間下界 > 0。
3. 打亂測試：把每個幣的 K 線報酬隨機換位置（成交量、持倉量、資金費率不動），跑同一流程；
   橫截面版本多做兩步：打亂前先扣掉每個幣在該段期間的平均漂移，並改成「有放回重抽」（見 shuffled_panel 說明）；
   扣成本前的平均夏普值 > 0.3 且 > 3 倍標準誤 → 判為有問題。
截斷、打亂兩項是程式本身的性質，只用重播開始（2023-01-01）以前的資料做，所以每次選拔時都已經可得；
延遲測試用每次選拔的回看窗。夏普值一律用每日報酬、年化 √365。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "composite_model"))
from cm.scoring import week_codes, boot_weights, ci95, _agg   # noqa: E402  地基的週區塊抽樣

from af.data import DAY_MS, BAR_MS
from af.runner import score_of, run_candidate

ANN_D = np.sqrt(365)


def sharpe_d(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    sd = x.std()
    return 0.0 if sd < 1e-12 else float(x.mean() / sd * ANN_D)


def _boot_sharpe_d(W, codes, v):
    n = W @ _agg(codes, np.ones(len(v)))
    m = (W @ _agg(codes, v)) / n
    var = (W @ _agg(codes, v ** 2)) / n - m ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 1e-24, m / np.sqrt(np.maximum(var, 1e-300)), 0.0) * ANN_D


def truncation_test(P, cand, t_max_ms, n=200, seed=0, full=None):
    full = score_of(P, cand) if full is None else full
    kmax = int(np.searchsorted(P.b, t_max_ms - BAR_MS))
    cand_rows = np.where(np.isfinite(full[:kmax]).any(axis=1))[0]
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(cand_rows, size=min(n, len(cand_rows)), replace=False))
    bad = []
    for k in pick:
        part = score_of(P.truncated(int(k)), cand)
        if not np.array_equal(full[k], part[k], equal_nan=True):
            bad.append(int(k))
    return {"n_tested": int(len(pick)), "n_mismatch": len(bad), "pass": len(bad) == 0,
            "examples_t": [int(P.b[k] + BAR_MS) for k in bad[:5]]}


def delay_verdict(orig: pd.Series, delayed: pd.Series, seed=0) -> dict:
    df = pd.DataFrame({"o": orig, "d": delayed}).dropna()
    s0, s1 = sharpe_d(df.o), sharpe_d(df.d)
    if len(df) < 14:
        return {"sharpe_orig": s0, "sharpe_delayed": s1, "checked": False, "pass": True, "note": "資料太少"}
    codes = week_codes(df.index.values * DAY_MS, int(df.index.values.min() * DAY_MS))
    W = boot_weights(codes.max() + 1, seed)
    diff = _boot_sharpe_d(W, codes, df.d.values) - _boot_sharpe_d(W, codes, df.o.values)
    ci = ci95(diff)
    checked = bool(s0 > 0)
    collapse = checked and (s0 - s1 > 1.0) and (s0 - s1 > 0.5 * abs(s0))
    better = checked and bool(np.isfinite(ci[0]) and ci[0] > 0)
    return {"sharpe_orig": s0, "sharpe_delayed": s1, "ci95": ci, "checked": checked,
            "flag_collapse": bool(collapse), "flag_better": bool(better), "pass": not (collapse or better)}


def shuffled_panel(P, seed, k_end):
    """前 k_end 列裡，每個幣把自己的 K 線報酬（開高低收、開盤後 1 小時價，相對前一根收盤）隨機換位置。"""
    rng = np.random.default_rng(seed)
    Q = type(P)(P.b, P.syms, dict(P.f))
    Q.d1_day, Q.d1_qv, Q.first_day, Q.specs = P.d1_day, P.d1_qv, P.first_day, P.specs
    cols = ("open", "high", "low", "close", "open1")
    new = {c: P.f[c].copy() for c in cols}
    for j in range(P.C):
        c = P.f["close"][:k_end, j]
        idx = np.where(np.isfinite(c) & np.isfinite(P.f["open"][:k_end, j]))[0]
        if len(idx) < 10:
            continue
        lo, hi = idx[0], idx[-1] + 1
        seg = slice(lo, hi)
        cl = P.f["close"][seg, j]
        prev = np.concatenate([[P.f["open"][lo, j]], cl[:-1]])
        rel = {k: P.f[k][seg, j] / prev for k in cols}
        bad = ~np.all([np.isfinite(rel[k]) for k in ("open", "high", "low", "close")], axis=0)
        if bad.any():                      # 中間有斷檔的幣只打亂連續有值的部分
            keep = ~bad
            for k in cols:
                rel[k] = np.where(keep, rel[k], 1.0)
        # 去掉每個幣在這段期間的平均漂移（幾何平均），讓打亂後的資料在「沒有可預測性」下期望值真的是 0。
        # 不去漂移的話，一整年暴跌的幣在打亂後早期也在跌，橫截面動能會白白賺到這段「全期平均」（等於偷看全期）。
        g = np.exp(np.mean(np.log(rel["close"])))
        for k in cols:
            rel[k] = rel[k] / g
        # 有放回地重抽（不是排列）：排列會讓去漂移後的路徑頭尾釘在同一個價位（像一座橋），
        # 價位偏高之後必然往回走 —— 任何「看價位」的訊號（例如溢價）會在打亂資料上白白賺錢。
        # 第一次重播就是因此把 12 個溢價變體全擋下（打亂後夏普約 7，見 實作說明.md D-08）。
        perm = rng.integers(0, hi - lo, size=hi - lo)
        path = P.f["open"][lo, j] * np.cumprod(rel["close"][perm])
        base = np.concatenate([[P.f["open"][lo, j]], path[:-1]])
        for k in cols:
            r = rel[k][perm]
            new[k][seg, j] = np.where(np.isfinite(r), base * r, np.nan)
    Q.f.update(new)
    return Q


def shuffle_test(P, cand, U, S, k0, k_end, capital, fee, runs=5):
    sh = []
    for s in range(runs):
        Q = shuffled_panel(P, 1000 + s, k_end)
        d, _ = run_candidate(Q, cand, U, S, k0, k_end, capital, fee)
        sh.append(sharpe_d(d.gross))
    s = np.asarray(sh)
    se = s.std(ddof=1) / np.sqrt(len(s))
    flag = bool(s.mean() > 0.3 and s.mean() > 3 * se)
    return {"n_shuffles": runs, "mean_sharpe": float(s.mean()), "se": float(se), "sharpes": [float(x) for x in s],
            "pass": not flag}
