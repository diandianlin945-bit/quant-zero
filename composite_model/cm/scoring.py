"""評分的尺（規格 1.6），所有實驗共用同一套程式。
- 三段切（開發 / 驗證 / 期末考），段與段之間至少空 7 天。
- 統計檢定：以「週」為單位的區塊抽樣，重抽 5,000 次，95% 信賴區間。
- 結論只有三種：通過、未通過、無法判定。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cm.timeutil import to_ms, DAY_MS, HOUR_MS, WEEK_MS, KLINE_BUFFER_MS

ANN = np.sqrt(24 * 365)
N_BOOT = 5000
PASS, FAIL, UNDET = "通過", "未通過", "無法判定"


@dataclass(frozen=True)
class Period:
    name: str
    start_ms: int          # 含
    end_ms: int            # 不含

    def mask(self, t_ms, horizon_hours: int = 1):
        """決定時點在本段內，而且它的結果（往後 horizon 小時）也完全落在本段內。"""
        t = np.asarray(t_ms, dtype="int64")
        close = t - KLINE_BUFFER_MS
        return (close >= self.start_ms) & (close + horizon_hours * HOUR_MS <= self.end_ms)


def make_periods(cfg: dict) -> dict:
    """cfg 例：{'dev': ['2020-01-01','2023-12-31'], 'val': [...], 'test': [...]}（日期皆含當日）。"""
    ps = {k: Period(k, to_ms(v[0]), to_ms(v[1]) + DAY_MS) for k, v in cfg.items()}
    order = [ps[k] for k in ("dev", "val", "test") if k in ps]
    for a, b in zip(order[:-1], order[1:]):
        if b.start_ms - a.end_ms < 7 * DAY_MS:
            raise ValueError(f"{a.name} 與 {b.name} 之間必須至少空 7 天")
    return ps


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    sd = x.std()
    return 0.0 if sd < 1e-12 else float(x.mean() / sd * ANN)


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"sharpe": 0.0, "total_return": 0.0, "ann_return": 0.0, "ann_vol": 0.0, "max_drawdown": 0.0, "hours": 0}
    eq = np.cumprod(1 + x)
    return {"sharpe": sharpe(x), "total_return": float(eq[-1] - 1), "ann_return": float(x.mean() * 8760),
            "ann_vol": float(x.std() * ANN), "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
            "hours": int(len(x))}


# ---------- 週區塊抽樣 ----------
def week_codes(t_ms, origin_ms):
    w = (np.asarray(t_ms, dtype="int64") - origin_ms) // WEEK_MS
    _, codes = np.unique(w, return_inverse=True)
    return codes


def boot_weights(n_blocks: int, seed: int, n_boot: int = N_BOOT):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot).astype(float)


def _agg(codes, v):
    return np.bincount(codes, weights=np.asarray(v, dtype=float), minlength=codes.max() + 1)


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 0.9 * N_BOOT:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def _boot_sharpe(W, codes, v):
    n = W @ _agg(codes, np.ones(len(v)))
    m = (W @ _agg(codes, v)) / n
    var = (W @ _agg(codes, v ** 2)) / n - m ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 1e-24, m / np.sqrt(np.maximum(var, 1e-300)), 0.0) * ANN


def sharpe_diff(pnl: pd.DataFrame, a: str, b: str, seed: int) -> dict:
    """a 的夏普值 − b 的夏普值，週區塊抽樣 95% 區間。pnl 索引為決定時點（毫秒）。"""
    x = pnl[[a, b]].dropna()
    if len(x) == 0:
        return {"a": 0.0, "b": 0.0, "diff": 0.0, "ci95": [float("nan")] * 2, "n_weeks": 0}
    codes = week_codes(x.index.values, int(x.index.values.min()))
    W = boot_weights(codes.max() + 1, seed)
    d = _boot_sharpe(W, codes, x[a].values) - _boot_sharpe(W, codes, x[b].values)
    sa, sb = sharpe(x[a].values), sharpe(x[b].values)
    return {"a": sa, "b": sb, "diff": sa - sb, "ci95": ci95(d), "n_weeks": int(codes.max() + 1)}


def sharpe_ci(x: pd.Series, seed: int) -> dict:
    x = x.dropna()
    codes = week_codes(x.index.values, int(x.index.values.min()))
    W = boot_weights(codes.max() + 1, seed)
    return {"sharpe": sharpe(x.values), "ci95": ci95(_boot_sharpe(W, codes, x.values))}


def group_mean_diffs(y: pd.Series, g: pd.Series, seed: int) -> dict:
    """各組（狀態）y 的平均，以及兩兩差異（j − i）的週區塊抽樣 95% 區間。"""
    df = pd.DataFrame({"y": y, "g": g}).dropna()
    df = df[df["g"] >= 0]
    ks = sorted(int(k) for k in df["g"].unique())
    out = {"means": {}, "hours": {}, "pairs": []}
    if len(df) == 0:
        return out
    codes = week_codes(df.index.values, int(df.index.values.min()))
    W = boot_weights(codes.max() + 1, seed)
    bm = {}
    for k in ks:
        m = (df["g"].values == k)
        out["means"][k] = float(df["y"].values[m].mean())
        out["hours"][k] = int(m.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            bm[k] = (W @ _agg(codes, np.where(m, df["y"].values, 0.0))) / (W @ _agg(codes, m.astype(float)))
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            i, j = ks[a], ks[b]
            out["pairs"].append({"i": i, "j": j, "diff": out["means"][j] - out["means"][i],
                                 "ci95": ci95(bm[j] - bm[i])})
    return out


def verdict_better(diff: float, ci) -> str:
    """「有沒有贏」的三種結論：通過＝點估計較高且區間不含 0；無法判定＝點估計較高但區間含 0；未通過＝點估計不高於對手。"""
    if not np.isfinite(diff) or diff <= 0:
        return FAIL
    if np.isfinite(ci[0]) and ci[0] > 0:
        return PASS
    return UNDET
