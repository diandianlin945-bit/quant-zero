"""三種狀態分法（規格 2.4）。
- 訓練只用開發期，20 組起始值取概似度最高者，之後參數凍結（存成文字檔）。
- 判斷狀態只用「到當下為止」的即時機率（向前濾波），取機率最高者；不使用任何事後平滑。
- 新狀態需連續 3 小時才算切換。
- 狀態編號依模型中「短波動」的平均由低到高排（0 = 波動最低）。純粹為了好讀，不影響結果。"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

VOL_IDX = 1     # z_vol24 在特徵中的位置


# ---------- 訓練 ----------
def _fit_one_hmm(args):
    X, lengths, k, seed = args
    from hmmlearn.hmm import GaussianHMM
    m = GaussianHMM(n_components=k, covariance_type="full", n_iter=300, tol=1e-2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m.fit(X, lengths)
            ll = float(m.score(X, lengths))
        except Exception:
            return None
    if not np.isfinite(ll):
        return None
    return ll, m.startprob_, m.transmat_, m.means_, m.covars_


def fit_hmm(X, lengths, k, seed, n_init, workers=4):
    jobs = [(X, lengths, k, seed + i) for i in range(n_init)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_fit_one_hmm, jobs))
    else:
        res = [_fit_one_hmm(j) for j in jobs]
    ok = [(i, r) for i, r in enumerate(res) if r is not None]
    i, (ll, pi, A, mu, cov) = max(ok, key=lambda x: (x[1][0], -x[0]))
    o = np.argsort(mu[:, VOL_IDX], kind="stable")
    return {"kind": "hmm", "k": k, "loglik": ll, "best_init": int(i), "n_init_ok": len(ok),
            "startprob": pi[o].tolist(), "transmat": A[np.ix_(o, o)].tolist(),
            "means": mu[o].tolist(), "covars": cov[o].tolist()}


def fit_gmm(X, k, seed, n_init):
    from sklearn.mixture import GaussianMixture
    m = GaussianMixture(n_components=k, covariance_type="full", n_init=n_init, max_iter=1000, tol=1e-4,
                        random_state=seed).fit(X)
    o = np.argsort(m.means_[:, VOL_IDX], kind="stable")
    return {"kind": "gmm", "k": k, "loglik": float(m.score(X) * len(X)),
            "weights": m.weights_[o].tolist(), "means": m.means_[o].tolist(), "covars": m.covariances_[o].tolist()}


# ---------- 判斷狀態（自己寫的直白版本，不依賴套件內部函式）----------
def _log_gauss(X, means, covars):
    out = np.empty((len(X), len(means)))
    d = X.shape[1]
    for j, (mu, S) in enumerate(zip(np.asarray(means), np.asarray(covars))):
        L = np.linalg.cholesky(S)
        y = np.linalg.solve(L, (X - mu).T)
        out[:, j] = -0.5 * (d * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (y ** 2).sum(axis=0))
    return out


def _lse(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def states_rule(p_abs_trend, p_vol24):
    """選項 1：0=弱趨勢低波動 1=強趨勢低波動 2=弱趨勢高波動 3=強趨勢高波動；-1=不可用。"""
    ok = np.isfinite(p_abs_trend) & np.isfinite(p_vol24)
    s = (p_abs_trend > 0.5).astype(int) + 2 * (p_vol24 > 0.5).astype(int)
    return np.where(ok, s, -1)


def states_gmm(model, X):
    ok = np.isfinite(X).all(axis=1)
    s = np.full(len(X), -1)
    if ok.any():
        lp = _log_gauss(X[ok], model["means"], model["covars"]) + np.log(np.asarray(model["weights"]))
        s[ok] = np.argmax(lp, axis=1)
    return s


def states_hmm(model, X, return_loglik=False):
    """向前濾波。第 i 列的狀態只用到第 i 列為止的資料。不可用的時點只做「往前推一步」、不更新，狀態記 -1。"""
    ok = np.isfinite(X).all(axis=1)
    with np.errstate(divide="ignore"):
        logA, logpi = np.log(np.asarray(model["transmat"])), np.log(np.asarray(model["startprob"]))
    lb = np.zeros((len(X), model["k"]))
    lb[ok] = _log_gauss(X[ok], model["means"], model["covars"])
    s = np.full(len(X), -1)
    alpha, started, total = None, False, 0.0
    for i in range(len(X)):
        if not started:
            if not ok[i]:
                continue
            a = logpi + lb[i]
            started = True
        else:
            pred = _lse(alpha[:, None] + logA, axis=0)
            a = pred + lb[i] if ok[i] else pred
        c = _lse(a)
        total += c if ok[i] else 0.0
        alpha = a - c
        if ok[i]:
            s[i] = int(np.argmax(alpha))
    return (s, total) if return_loglik else s


def debounce(raw, n=3):
    """最短持續：新狀態要連續 n 小時才算切換。不可用的時點記 -1 並重新開始。"""
    out = np.full(len(raw), -1)
    cur, run_val, run_len = -1, -1, 0
    for i, r in enumerate(raw):
        if r < 0:
            cur, run_val, run_len = -1, -1, 0
            continue
        run_len = run_len + 1 if r == run_val else 1
        run_val = r
        if cur == -1 or (r != cur and run_len >= n):
            cur = r
        out[i] = cur
    return out


def infer(model, feats, min_run):
    """feats：features.build_features 的輸出。回傳去抖動後的狀態（numpy 陣列）。"""
    from experiments.state_r1_v2.features import Z
    if model["kind"] == "rule":
        raw = states_rule(feats["p_abs_trend"].values, feats["p_vol24"].values)
    elif model["kind"] == "gmm":
        raw = states_gmm(model, feats[Z].values)
    else:
        raw = states_hmm(model, feats[Z].values)
    return debounce(raw, min_run)
