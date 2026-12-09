"""三種狀態分法（規格第 4 節）。
選項 1：人工規則 4 格。
選項 2：隱藏狀態模型（高斯 HMM），只用「向前濾波」判斷狀態，不用事後平滑。
選項 3：高斯混合分群。
選項 2、3：每月 1 日 00:00（UTC）用到當下為止的全部歷史重訓一次，下個月整月沿用該模型。
狀態編號每次重訓後依「模型中該狀態的短波動平均值」由低到高排序。"""
import warnings

import numpy as np
import pandas as pd
from hmmlearn import _hmmc
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture

from config import FEATURES, MIN_TRAIN, N_SEEDS, MODEL_SEED

VOL_IDX = FEATURES.index("vol24")


def valid_mask(z):
    return z[FEATURES + ["abs_trend"]].notna().all(axis=1).values


def eval_start(z):
    """第一個「之前已有至少 MIN_TRAIN 筆有效特徵」的月初。三種方法共用同一個起點。"""
    v = valid_mask(z)
    t_enough = z.index[np.flatnonzero(v)[MIN_TRAIN - 1]]      # 第 MIN_TRAIN 筆有效特徵的時刻
    m = (t_enough + pd.Timedelta(hours=1)).to_period("M").to_timestamp()
    if m < t_enough + pd.Timedelta(hours=1):
        m = (m.to_period("M") + 1).to_timestamp()
    return m


def month_grid(start, end):
    """[start, end] 內的月初列表，外加最後一個月的下一個月初當作右界。"""
    ms = list(pd.date_range(start, end, freq="MS"))
    ms.append((ms[-1].to_period("M") + 1).to_timestamp())
    return ms


def option1(z):
    """|趨勢強度| 高/低 × 短波動 高/低，以過去 180 天中位數為界。
    0=弱趨勢低波動 1=強趨勢低波動 2=弱趨勢高波動 3=強趨勢高波動；-1=資料不足。"""
    s = (z["abs_trend"] > 0.5).astype(int) + 2 * (z["vol24"] > 0.5).astype(int)
    s[~valid_mask(z)] = -1
    return s.astype(int)


def _fit_hmm(X, k, prev):
    cands = []
    for i in range(N_SEEDS):
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=200, tol=0.1,
                        random_state=MODEL_SEED + i)
        cands.append(m)
    if prev is not None:     # 以上個月的模型當其中一個起點
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=200, tol=0.1,
                        init_params="", random_state=MODEL_SEED)
        m.startprob_, m.transmat_ = prev.startprob_.copy(), prev.transmat_.copy()
        m.means_, m.covars_ = prev.means_.copy(), prev.covars_.copy()
        cands.append(m)
    best, best_ll = None, -np.inf
    for m in cands:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(X)
                ll = m.score(X)
            except Exception:
                continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("HMM 訓練失敗")
    return best, best_ll


def _filter_hmm(model, X):
    """向前濾波：第 t 列只用到 X[:t+1]。回傳每一列機率最高的狀態。"""
    lp = model._compute_log_likelihood(X)
    _, fwd = _hmmc.forward_log(model.startprob_, model.transmat_, lp)
    return np.argmax(fwd, axis=1)


def walk_forward(z, kind, k, start, end, log=None):
    """kind：'hmm' 或 'gmm'；k：狀態數。回傳 [start, end] 的狀態序列（-1 = 無）。"""
    idx = z.index
    X = z[FEATURES].values
    v = valid_mask(z)
    first = int(np.flatnonzero(v)[0])
    assert v[first:].all(), "有效特徵必須連續"
    out = pd.Series(-1, index=idx, dtype=int)
    info = []
    prev = None
    grid = month_grid(start, end)
    for m0, m1 in zip(grid[:-1], grid[1:]):
        i0 = idx.searchsorted(m0)          # 第一個 >= m0 的位置
        i1 = min(idx.searchsorted(m1), len(idx))
        if i0 >= len(idx):
            break
        Xtr = X[first:i0]                  # 嚴格早於月初的全部歷史
        assert len(Xtr) >= MIN_TRAIN
        if kind == "hmm":
            model, ll = _fit_hmm(Xtr, k, prev)
            prev = model
            lab = _filter_hmm(model, X[first:i1])[i0 - first:]
        else:
            model = GaussianMixture(n_components=k, covariance_type="full", n_init=N_SEEDS,
                                    max_iter=500, random_state=MODEL_SEED)
            model.fit(Xtr)
            ll = model.score(Xtr) * len(Xtr)
            lab = model.predict(X[i0:i1])
        order = np.argsort(model.means_[:, VOL_IDX], kind="stable")   # 低波動 -> 高波動
        rank = np.empty(k, dtype=int)
        rank[order] = np.arange(k)
        out.iloc[i0:i1] = rank[lab]
        info.append({"month": str(m0.date()), "n_train": int(len(Xtr)), "loglik": float(ll),
                     "means_sorted": np.round(model.means_[order], 4).tolist()})
        if log:
            log(f"{kind}{k} {m0.date()} n={len(Xtr)}")
    return out.loc[start:end], info
