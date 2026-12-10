"""防偷看檢查（規格 1.4）。每個新特徵都必須通過才能使用。

1. 截斷測試：隨機抽 200 個時點 t，只給 t 以前「可得」的資料重算，結果必須與全量計算在 t 的值完全相同。
2. 延遲測試：特徵多延後 1 小時，績效應只小幅變差。
   地基 v1.1 勘誤：只有「未延後的績效為正」時才判定；未延後績效為負者只記錄數字，不判定、不觸發調查
   （本來就在賠錢的打法，延後進場少賠是正常現象，不代表偷看）。
   判為有問題的門檻（寫死）：
   - 大幅崩壞：夏普值下降超過 1.0，且下降幅度超過原值的一半。
   - 反而變好：延後版 − 原版 的夏普差，95% 區間下界 > 0。
3. 打亂測試：把報酬序列隨機打亂後跑同一流程，扣成本前的績效應接近零。
   判為有問題的門檻（寫死）：多次打亂的平均夏普值 > 0.3，且超過其 3 倍標準誤。"""
import numpy as np
import pandas as pd

from cm.access import as_of
from cm.scoring import sharpe, sharpe_diff


def truncation_test(feature_fn, klines, funding, n=200, seed=0, t_min=None, t_max=None) -> dict:
    """feature_fn(klines, funding) → 以決定時點（毫秒）為索引的特徵表。"""
    full = feature_fn(klines, funding)
    cand = full.index[full.notna().any(axis=1)].values
    if t_min is not None:
        cand = cand[cand >= t_min]
    if t_max is not None:
        cand = cand[cand < t_max]
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    bad = []
    for t in pick:
        part = feature_fn(as_of(klines, t), as_of(funding, t))
        a = full.loc[t].values.astype(float)
        b = part.loc[t].values.astype(float) if t in part.index else np.full(len(a), np.nan)
        if not np.array_equal(a, b, equal_nan=True):
            cols = [c for c, x, y in zip(full.columns, a, b) if not (x == y or (np.isnan(x) and np.isnan(y)))]
            bad.append({"t_ms": int(t), "columns": cols})
    return {"n_tested": int(len(pick)), "n_mismatch": len(bad), "pass": len(bad) == 0, "examples": bad[:5],
            "mismatch_columns": sorted({c for b in bad for c in b["columns"]})}


def delay_test(pnl0: pd.Series, pnl1: pd.Series, seed=0) -> dict:
    """pnl0：原版逐小時損益；pnl1：所有特徵延後 1 小時後的損益。"""
    df = pd.DataFrame({"orig": pnl0, "delayed": pnl1}).dropna()
    r = sharpe_diff(df, "delayed", "orig", seed)
    s0, s1 = r["b"], r["a"]
    checked = bool(s0 > 0)                           # v1.1：未延後績效為正才判定
    collapse = checked and (s0 - s1 > 1.0) and (s0 - s1 > 0.5 * abs(s0))
    better = checked and bool(np.isfinite(r["ci95"][0]) and r["ci95"][0] > 0)
    return {"sharpe_orig": s0, "sharpe_delayed": s1, "diff": s1 - s0, "ci95": r["ci95"], "checked": checked,
            "flag_collapse": bool(collapse), "flag_better": bool(better), "pass": not (collapse or better),
            "note": "" if checked else "未延後績效為負：只記錄數字，不判定"}


def shuffle_klines(klines: pd.DataFrame, seed: int) -> pd.DataFrame:
    """把每根 K 線的報酬（相對前一根收盤的開高低收）隨機換位置，重建價格路徑。成交量與時間不動。"""
    k = klines.reset_index(drop=True).copy()
    prev = k["close"].shift(1)
    prev.iloc[0] = k["open"].iloc[0]
    rel = {c: (k[c] / prev).values for c in ("open", "high", "low", "close")}
    perm = np.random.default_rng(seed).permutation(len(k))
    path = k["open"].iloc[0] * np.cumprod(rel["close"][perm])
    base = np.concatenate([[k["open"].iloc[0]], path[:-1]])
    for c in ("open", "high", "low", "close"):
        k[c] = base * rel[c][perm]
    return k


def shuffle_verdict(sharpes) -> dict:
    s = np.asarray(sharpes, dtype=float)
    se = s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else float("inf")
    flag = bool(s.mean() > 0.3 and s.mean() > 3 * se)
    return {"n_shuffles": int(len(s)), "mean_sharpe": float(s.mean()), "se": float(se),
            "min": float(s.min()), "max": float(s.max()), "pass": not flag}
