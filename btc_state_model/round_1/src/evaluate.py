"""兩把尺與附加檢查（規格第 6 節）。信賴區間一律用「以日為單位的區塊抽樣」。"""
import itertools

import numpy as np
import pandas as pd

from config import (N_BOOT, BOOT_SEED, HOURS_PER_YEAR, MIN_DAYS_PER_STATE, FWD)
from backtest import net_pnl, switch_position


# ---------- 抽樣 ----------
def block_weights(block_ids, n_boot=N_BOOT, seed=BOOT_SEED):
    """block_ids：每個區塊（日）一個代碼 0..D-1。回傳 (n_boot, D) 的抽中次數矩陣。"""
    D = int(block_ids.max()) + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(D, np.full(D, 1.0 / D), size=n_boot).astype(np.float64)


def _codes(index, block_days=1):
    day = (index.normalize() - index.normalize().min()).days.values // block_days
    _, codes = np.unique(day, return_inverse=True)
    return codes


def _agg(codes, values):
    """把逐小時數值加總到區塊。values: (n,) 或 (n, m)"""
    D = codes.max() + 1
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        return np.bincount(codes, weights=v, minlength=D)
    return np.stack([np.bincount(codes, weights=v[:, j], minlength=D) for j in range(v.shape[1])], axis=1)


def _ci(x, alpha=0.05):
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


# ---------- 尺 A ----------
def forward_targets(d, net):
    """每個決定時刻「接下來 24 小時」的：實現波動、追趨勢扣成本報酬、逆勢扣成本報酬。"""
    sq = d["logret"] ** 2
    return pd.DataFrame({
        "vol": np.sqrt(sq.rolling(FWD).sum().shift(-FWD)),
        "trend": net["trend"].rolling(FWD).sum().shift(-(FWD - 1)),
        "rev": net["rev"].rolling(FWD).sum().shift(-(FWD - 1)),
    })


def ruler_a(states, fwd, t0, t1, block_days=1):
    df = fwd.loc[t0:t1].copy()
    df["s"] = states.reindex(df.index)
    df = df.dropna()
    df = df[df["s"] >= 0]
    df["s"] = df["s"].astype(int)
    ks = sorted(df["s"].unique())
    codes = _codes(df.index, block_days)
    W = block_weights(codes)
    days_present = {k: int(pd.Series(df.index.normalize()[df["s"].values == k]).nunique()) for k in ks}
    cnt = {k: _agg(codes, (df["s"].values == k).astype(float)) for k in ks}
    res = {"n_hours": int(len(df)), "n_blocks": int(codes.max() + 1), "states": {}, "pairs": []}
    boot_mean = {}
    for k in ks:
        m = df["s"].values == k
        res["states"][str(k)] = {"hours": int(m.sum()), "share": float(m.mean()), "days_present": days_present[k]}
        n_b = W @ cnt[k]
        for col in ("vol", "trend", "rev"):
            res["states"][str(k)][f"mean_{col}"] = float(df.loc[m, col].mean())
            s_b = W @ _agg(codes, np.where(m, df[col].values, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                boot_mean[(k, col)] = s_b / n_b
    elig = [(i, j) for i, j in itertools.combinations(ks, 2)
            if days_present[i] >= MIN_DAYS_PER_STATE and days_present[j] >= MIN_DAYS_PER_STATE]
    n_tests = max(1, 2 * len(elig))
    for i, j in itertools.combinations(ks, 2):
        ok = (i, j) in elig
        for col in ("vol", "trend", "rev"):
            diff = boot_mean[(j, col)] - boot_mean[(i, col)]
            point = res["states"][str(j)][f"mean_{col}"] - res["states"][str(i)][f"mean_{col}"]
            ci = _ci(diff)
            ci_bonf = _ci(diff, 0.05 / n_tests)
            res["pairs"].append({
                "i": int(i), "j": int(j), "metric": col, "eligible": bool(ok), "diff": float(point),
                "ci95": ci, "sig": bool(ok and (ci[0] > 0 or ci[1] < 0)),
                "ci_bonf": ci_bonf, "sig_bonf": bool(ok and (ci_bonf[0] > 0 or ci_bonf[1] < 0)),
            })
    res["pass_vol"] = any(p["sig"] for p in res["pairs"] if p["metric"] == "vol")
    res["pass"] = any(p["sig"] for p in res["pairs"] if p["metric"] in ("trend", "rev"))
    res["pass_bonf_reference"] = any(p["sig_bonf"] for p in res["pairs"] if p["metric"] in ("trend", "rev"))
    res["n_sig_pairs"] = int(sum(p["sig"] for p in res["pairs"] if p["metric"] in ("trend", "rev")))
    res["n_tests"] = int(n_tests)
    return res


# ---------- 尺 B ----------
def build_table(states, net, t0, t1):
    """開發期：每個狀態取扣成本平均報酬最高的打法；都不是正的就空手。"""
    s = states.loc[t0:t1]
    s = s[s >= 0]
    tab, detail = {}, {}
    for k in sorted(s.unique()):
        ix = s.index[s.values == k]
        mt, mr = float(net["trend"].reindex(ix).mean()), float(net["rev"].reindex(ix).mean())
        best = "trend" if mt >= mr else "rev"
        choice = best if max(mt, mr) > 0 else "flat"
        tab[str(int(k))] = choice
        detail[str(int(k))] = {"hours": int(len(ix)), "mean_trend": mt, "mean_rev": mr, "choice": choice}
    return tab, detail


def _sharpe_from_sums(s1, s2, n):
    mean = s1 / n
    var = s2 / n - mean ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(var > 1e-18, mean / np.sqrt(np.maximum(var, 1e-300)), 0.0)
    return sh * np.sqrt(HOURS_PER_YEAR)


def sharpe_table(pnl, t0, t1, block_days=1):
    """pnl：各欄為一種打法的逐小時扣成本損益。回傳點估計與抽樣分布。"""
    x = pnl.loc[t0:t1].dropna()
    codes = _codes(x.index, block_days)
    W = block_weights(codes)
    n = _agg(codes, np.ones(len(x)))
    nb = W @ n
    point, boot, stats = {}, {}, {}
    for c in x.columns:
        v = x[c].values
        point[c] = float(_sharpe_from_sums(v.sum(), (v ** 2).sum(), len(v)))
        boot[c] = _sharpe_from_sums(W @ _agg(codes, v), W @ _agg(codes, v ** 2), nb)
        eq = np.cumprod(1 + v)
        stats[c] = {"sharpe": point[c], "total_return": float(eq[-1] - 1),
                    "ann_return": float(v.mean() * HOURS_PER_YEAR),
                    "ann_vol": float(v.std() * np.sqrt(HOURS_PER_YEAR)),
                    "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min())}
    return point, boot, stats, int(len(x)), int(codes.max() + 1)


OPPONENTS = ["trend", "rev", "half", "bh"]


def ruler_b(pnl, name, t0, t1, block_days=1):
    point, boot, stats, n, nb = sharpe_table(pnl[[name] + OPPONENTS], t0, t1, block_days)
    best = max(OPPONENTS, key=lambda c: point[c])
    diff = boot[name] - boot[best]
    ci = _ci(diff)
    return {"n_hours": n, "n_blocks": nb, "sharpe": point[name], "stats": stats[name],
            "best_opponent": best, "best_opponent_sharpe": point[best],
            "diff": point[name] - point[best], "ci95": ci,
            "pass": bool(point[name] > point[best] and ci[0] > 0)}


def compare_sharpe(pnl, a, b, t0, t1, block_days=1):
    """a 的夏普值 − b 的夏普值，及其 95% 信賴區間。"""
    point, boot, _, _, _ = sharpe_table(pnl[[a, b]], t0, t1, block_days)
    ci = _ci(boot[a] - boot[b])
    return {"diff": point[a] - point[b], "ci95": ci, "sig_better": bool(point[a] > point[b] and ci[0] > 0)}


# ---------- 附加檢查 ----------
def durations(states, t0, t1):
    s = states.loc[t0:t1]
    s = s[s >= 0].values
    if len(s) == 0:
        return {"median": float("nan"), "mean": float("nan"), "n_runs": 0}
    cut = np.flatnonzero(np.diff(s) != 0)
    edges = np.concatenate([[-1], cut, [len(s) - 1]])
    runs = np.diff(edges)
    return {"median": float(np.median(runs)), "mean": float(runs.mean()), "n_runs": int(len(runs))}
