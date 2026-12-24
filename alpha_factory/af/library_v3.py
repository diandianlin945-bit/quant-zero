"""方法 v3（事前登記_方法v3_整庫合成.md）：每日向量化量尺。
第 i 個決定日 = 開盤 16:00 那根收盤（00:00 UTC）決定、下一根開盤成交、持有到隔天同一時間。"""
import numpy as np
import pandas as pd

from af.candidates import load_candidates, buffered_targets, decision_mask
from af.data import DAY_MS, ROOT
from af.signals import FUNCS

WIDE = ("F01 F02 F03 F04 F05 F06 F07 F08 F09 F10 F11 E01 E02 G01 G02 G03 H01 H02 J01 J02 M01 M02 N01 N02 N03 N04 N05 N06 N07 "
        "P02 P03 P04 S01 S02 S03 Z01 L01").split()
FILES = "families families_batch2 families_batch3 families_batch4 families_batch7 families_batch8 families_batch11 families_batch12a " \
        "families_batch16 families_batch28 families_batch33".split()
LAMBDA, CAP, VOL_D, BETA_D = 0.2, 0.05, 30, 60


def library():
    """家族代號 → (名稱, 函式, 回看長度清單)，照原本登記的格點。"""
    out = {}
    for fl in FILES:
        cands, fams = load_candidates(ROOT / "設定" / f"{fl}.yaml")
        for fid, f in fams.items():
            if fid[:3] in WIDE:
                out[fid[:3]] = (f["name"], f["fn"], list(f["grid"]["L_days"]))
    assert sorted(out) == sorted(WIDE), set(WIDE) ^ set(out)
    return {k: out[k] for k in WIDE}


class Daily:
    """把 8 小時寬表整理成每日決定用的陣列；delay=1 表示晚一天成交。"""
    def __init__(self, P, U, S, fee, delay=0):
        self.P, self.fee = P, fee
        rows = np.where(decision_mask(P, "1d"))[0]
        rows = rows[rows + 4 + 3 * delay < P.T]
        self.rows, D = rows, 3 * delay
        self.day = (P.b[rows] + 8 * 3_600_000) // DAY_MS
        op = pd.DataFrame(P.f["open"])
        self.can = np.isfinite(P.f["open"][rows + 1 + D])
        ff = op.ffill().values
        with np.errstate(all="ignore"):
            r = ff[rows + 4 + D] / ff[rows + 1 + D] - 1
        self.ret = np.where(np.isfinite(r), r, 0.0)
        fu = np.where(np.isfinite(P.f["fund"]), P.f["fund"], 0.0)
        self.fund = sum(fu[rows + 1 + D + j] for j in range(3))
        self.slip = np.where(np.isfinite(S[rows]), S[rows], 0.001)
        self.U = U[rows] & np.isfinite(P.f["close"][rows])
        c = P.f["close"]
        lr = np.full(c.shape, np.nan)
        with np.errstate(all="ignore"):
            lr[1:] = np.log(c[1:] / c[:-1])
            um = np.nanmean(np.where(U, lr, np.nan), axis=1)
        L = pd.DataFrame(lr)
        self.vol = (L.rolling(VOL_D * 3, min_periods=VOL_D * 3 - 9).std().values * np.sqrt(3 * 365))[rows]
        m, w, mp = pd.Series(um), BETA_D * 3, 20 * 3                      # 上市未滿 60 天者至少 20 天
        X = pd.DataFrame(np.where(np.isfinite(lr), um[:, None], np.nan))
        Y = L.where(X.notna())
        ro = lambda d: d.rolling(w, min_periods=mp).mean()
        mx, my = ro(X), ro(Y)
        self.beta = ((ro(X * Y) - mx * my) / (ro(X * X) - mx ** 2)).values[rows]
        self.ok = self.U & np.isfinite(self.vol) & (self.vol > 0.05) & np.isfinite(self.beta)
        self.T, self.C = self.ret.shape

    def rank(self, s):
        """宇宙內排名 −0.5～0.5；沒分數為 nan。"""
        x = pd.DataFrame(np.where(self.ok & np.isfinite(s), s, np.nan))
        n = x.notna().sum(axis=1).values[:, None]
        with np.errstate(all="ignore"):
            r = (x.rank(axis=1).values - 0.5) / n - 0.5
        return np.where(n >= 10, r, np.nan)

    def family_rank(self, fn, Ls):
        a = np.stack([self.rank(FUNCS[fn](self.P, L)[self.rows]) for L in Ls])
        cnt = np.isfinite(a).sum(axis=0)
        with np.errstate(all="ignore"):
            return np.where(cnt > 0, np.nansum(a, axis=0) / cnt, np.nan)

    def size(self, x):
        """分數 → 目標權重：÷波動、上限、對美元與 beta 中性化、總曝險 1。"""
        W = np.zeros((self.T, self.C))
        for i in range(self.T):
            j = np.where(self.ok[i] & np.isfinite(x[i]))[0]
            if len(j) < 10:
                continue
            w = x[i, j] / self.vol[i, j]
            g = np.abs(w).sum()
            if g <= 0:
                continue
            w = np.clip(w / g, -CAP, CAP)
            B = np.column_stack([np.ones(len(j)), self.beta[i, j]])
            w = w - B @ np.linalg.lstsq(B, w, rcond=None)[0]
            g = np.abs(w).sum()
            if g > 0:
                W[i, j] = w / g
        return W

    def simulate(self, W, lam=LAMBDA, start=0):
        """逐日往目標走 lam；回傳每日 gross/funding/cost/net/net2。"""
        w = np.zeros(self.C)
        out = np.zeros((self.T, 3))
        for i in range(start, self.T):
            tgt = np.where(self.can[i], w + lam * (W[i] - w), 0.0)
            # 剩很少又沒有目標的部位直接平掉
            tgt = np.where((W[i] == 0) & (np.abs(tgt) < 2e-4), 0.0, tgt)
            cost = np.sum(np.abs(tgt - w) * (self.fee + self.slip[i]))
            g = float(tgt @ self.ret[i])
            out[i] = g, -float(tgt @ self.fund[i]), -cost
            w = tgt * (1 + self.ret[i]) / (1 + g)
        d = pd.DataFrame(out, columns=["gross", "funding", "cost"], index=self.day)
        d["net"] = d.sum(axis=1)
        d["net2"] = d.net + d.cost
        return d

    def buffered(self, s, n=20):
        """舊量尺：每邊 n 檔＋緩衝帶（每天調回等權，和引擎一致）。"""
        full = np.ones(self.T, bool)
        return buffered_targets(s[self.rows], self.P_U, self.trading, n, full)


def attach_old(D, U):
    D.P_U, D.trading = U[D.rows], np.isfinite(D.P.f["close"][D.rows])
    return D


def month_first(day):
    """每個決定日所屬月份的第一個決定日序號。"""
    ym = pd.to_datetime(day * DAY_MS, unit="ms").strftime("%Y%m").values
    return np.r_[True, ym[1:] != ym[:-1]]


def eb_weights(net, day, tau=0.5, min_days=180):
    """B：月初用到前一天為止的每日淨報酬（T×F，nan=還沒開始）→ 收縮後的非負權重。"""
    T, F = net.shape
    W, cur = np.zeros((T, F)), np.zeros(F)
    for i in np.where(month_first(day))[0].tolist():
        past = net[:max(i - 1, 0)]                 # 再多留一天：昨天的報酬今天 00:00 才結算
        n = np.isfinite(past).sum(axis=0)
        use = np.where(n >= min_days)[0]
        cur = np.zeros(F)
        if len(use) >= 5:
            X = past[:, use]
            mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
            sr, yrs = mu / sd * np.sqrt(365), n[use] / 365
            post = (sr * yrs + sr.mean() / tau ** 2) / (yrs + 1 / tau ** 2)
            R = pd.DataFrame(X).corr(min_periods=90).fillna(0).values
            R = 0.5 * R + 0.5 * np.eye(len(use))
            w = np.clip(np.linalg.solve(R, post), 0, None) / sd
            if w.sum() > 0:
                cur[use] = w / w.sum()
        nxt = np.where(month_first(day))[0]
        e = nxt[nxt > i]
        W[i:(e[0] if len(e) else T)] = cur
    return W
