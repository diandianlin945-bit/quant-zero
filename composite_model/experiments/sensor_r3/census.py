"""第 3 輪的檢定（規格 2.4）。沒有模型、沒有打法、沒有需要訓練的東西。
每個特徵：依排名百分位切五等分 → 比較最高組與最低組「接下來的結果」的平均。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cm.costs import interval_returns, make_bars
from cm.scoring import Period
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, fmt, to_ms
from experiments.sensor_r3.features import NAMES, build_features, quintile


# ---------- 資料 ----------
def load_tables(acc, symbol="BTCUSDT"):
    return {"k": acc.klines(symbol), "f": acc.funding(symbol), "m": acc.table("metrics_5m", symbol), "prem": acc.table("premium_1h", symbol),
            "spot": acc.table("spot_klines_1h", symbol), "pc": acc.table("um_panel_1h", "close"), "pq": acc.table("um_panel_1h", "quote_volume"),
            "st": acc.table("stablecoins_1d", "ALL")}


def as_of_tables(tb, t):
    return {k: v[v["available_time_ms"] <= int(t)].reset_index(drop=True) for k, v in tb.items()}


def outcomes_from_R(R, hz):
    """R[i] = 決定時點 i 之後那一個小時的報酬（下一根開盤 → 再下一根開盤）。
    接下來 H 小時報酬 = 連乘；接下來 H 小時實現波動 = 逐小時報酬平方和開根號。任何一小時缺 → 不可用。"""
    out = {}
    for name, H in hz.items():
        s = pd.Series(R)
        if name.startswith("vol"):
            out[name] = np.sqrt((s ** 2).rolling(H, min_periods=H).sum().shift(-(H - 1))).values
        else:
            out[name] = np.expm1(np.log1p(s).rolling(H, min_periods=H).sum().shift(-(H - 1))).values
    return out


class Ctx:
    def __init__(self, tb, cfg, F=None):
        self.cfg, self.tb = cfg, tb
        self.F = build_features(tb, cfg["features"]) if F is None else F
        self.idx = self.F.index.values
        self.close_ms = self.idx - KLINE_BUFFER_MS
        self.n = len(self.idx)
        bars = make_bars(tb["k"])
        self.R = interval_returns(bars).reindex(self.F.index).values
        self.hz = dict(cfg["census"]["outcomes"])
        self.Y = outcomes_from_R(self.R, self.hz)
        c = cfg["census"]
        self.test = Period("test", to_ms(c["test"][0]), to_ms(c["test"][1]) + DAY_MS)
        self.ref = Period("reference", to_ms(c["reference"][0]), to_ms(c["reference"][1]) + DAY_MS)
        self.years = list(range(int(c["test"][0][:4]), int(c["test"][1][:4]) + 1))
        self.year_of = pd.to_datetime(self.close_ms, unit="ms").year.values
        self.Q = {f: quintile(self.F[f"p_{f}"].values) for f in NAMES}

    def mask(self, period, H):
        """決定時點在期間內，而且結果（往後 H 小時、以再下一根開盤結算，所以多留 1 小時）完全落在期間內。"""
        return period.mask(self.idx, H + 1)


# ---------- 檢定 ----------
def tb_test(close_ms, y, q, t0, n_boot, seed, hi=4, lo=0):
    """最高組平均 − 最低組平均。「特徵與結果無關」的假設下：組別留在原位，把結果以「週」為單位整塊重抽（放回）蓋上去。雙尾。
    close_ms, y, q：期間內「結果可用」的每個小時；q = -1 表示該小時特徵不可用。"""
    out = {"means": {}, "hours": {}}
    for k in range(5):
        sel = q == k
        out["hours"][str(k)] = int(sel.sum())
        out["means"][str(k)] = float(y[sel].mean()) if sel.any() else None
    nh, nl = out["hours"][str(hi)], out["hours"][str(lo)]
    out.update({"n_hours": int((q >= 0).sum()), "diff": None, "p": None, "p_shift": None, "n_weeks": 0, "spearman": None})
    if nh == 0 or nl == 0:
        return out
    obs = out["means"][str(hi)] - out["means"][str(lo)]
    w = ((close_ms - t0) // WEEK_MS).astype(int)
    h = (((close_ms - t0) % WEEK_MS) // HOUR_MS).astype(int)
    nW = int(w.max()) + 1
    Y, V = np.zeros((nW, 168)), np.zeros((nW, 168))
    Y[w, h], V[w, h] = y, 1.0
    use = np.flatnonzero(V.sum(axis=1) > 0)                # 只從有資料的週裡抽
    draws = use[np.random.default_rng(seed).integers(0, len(use), size=(n_boot, nW))]
    ar = np.arange(nW)[None, :]
    m = []
    for k in (hi, lo):
        I = np.zeros((nW, 168))
        I[w[q == k], h[q == k]] = 1.0
        A, C = I @ Y.T, I @ V.T                            # A[位置週, 來源週]
        with np.errstate(divide="ignore", invalid="ignore"):
            m.append(A[ar, draws].sum(axis=1) / C[ar, draws].sum(axis=1))
    tb = m[0] - m[1]
    ok = np.isfinite(tb)
    out.update({"diff": float(obs), "p": float((1 + (np.abs(tb[ok]) >= abs(obs) - 1e-15).sum()) / (ok.sum() + 1)), "n_weeks": int(len(use)),
                "null_sd": float(tb[ok].std())})
    mm = [out["means"][str(k)] for k in range(5)]
    if all(v is not None for v in mm):
        out["spearman"] = float(spearmanr(range(5), mm).statistic)
    return out


def shift_p(close_ms, y, q, t0, t1, hi=4, lo=0, min_shift=168):
    """參考用（不作裁定）：把結果序列相對於特徵「整段平移」任意小時數（環狀），看實際差距排在第幾名。
    這個做法保留特徵與結果各自的所有時間結構，對變化很慢的特徵比較嚴格。"""
    n = int((t1 - t0) // HOUR_MS)
    pos = ((close_ms - t0) // HOUR_MS).astype(int)
    y0, v = np.zeros(n), np.zeros(n)
    y0[pos], v[pos] = y, 1.0
    fy, fv = np.fft.rfft(y0), np.fft.rfft(v)
    T = []
    for k in (hi, lo):
        g = np.zeros(n)
        g[pos[q == k]] = 1.0
        fg = np.conj(np.fft.rfft(g))
        S, N = np.fft.irfft(fg * fy, n), np.fft.irfft(fg * fv, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            T.append(S / np.where(N > 0.5, N, np.nan))
    T = T[0] - T[1]
    if n <= 2 * min_shift or not np.isfinite(T[0]):
        return None
    alt = T[min_shift: n - min_shift]
    alt = alt[np.isfinite(alt)]
    return float((1 + (np.abs(alt) >= abs(T[0]) - 1e-15).sum()) / (len(alt) + 1))


def bh(p, level):
    """Benjamini–Hochberg。回傳（是否顯著, 校正後 p 值）。"""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool), np.zeros(0)
    order = np.argsort(p, kind="stable")
    adj = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out <= level, out


def one_feature(ctx, f, fi, target, Y=None, n_boot=None, with_shift=True, with_ref=True):
    """一個特徵 × 一個結果：三年合計（或縮短後的可用年份）、分年、參考期。"""
    c = ctx.cfg["census"]
    H = ctx.hz[target]
    y = (ctx.Y if Y is None else Y)[target]
    q = ctx.Q[f]
    n_boot = c["n_boot"] if n_boot is None else n_boot
    seed = ctx.cfg["seed"] + 31 * fi + {"ret24": 0, "ret72": 1, "vol24": 2}[target]
    base = ctx.mask(ctx.test, H) & np.isfinite(y)
    share, complete = {}, []
    for yr in ctx.years:
        my = base & (ctx.year_of == yr)
        share[str(yr)] = float((q[my] >= 0).mean()) if my.any() else 0.0
        if share[str(yr)] >= c["year_min_share"]:
            complete.append(yr)
    adjudicated = len(complete) >= 2
    use_years = complete if adjudicated else ctx.years           # 不作裁定者：把 2022 ～ 2024 內可用的小時全部列出當參考
    sel = base & np.isin(ctx.year_of, use_years)
    t0 = to_ms(f"{min(use_years)}-01-01")
    res = tb_test(ctx.close_ms[sel], y[sel], q[sel], t0, n_boot, seed)
    if with_shift and len(use_years) == max(use_years) - min(use_years) + 1:
        res["p_shift"] = shift_p(ctx.close_ms[sel], y[sel], q[sel], t0, to_ms(f"{max(use_years) + 1}-01-01"))
    yearly, signs = {}, []
    for yr in ctx.years:
        my = base & (ctx.year_of == yr)
        qq, yy = q[my], y[my]
        nh, nl = int((qq == 4).sum()), int((qq == 0).sum())
        enough = min(nh, nl) >= c["min_group_hours_per_year"]
        d = float(yy[qq == 4].mean() - yy[qq == 0].mean()) if min(nh, nl) > 0 else None
        yearly[str(yr)] = {"diff": d, "hours_high": nh, "hours_low": nl, "share_available": share[str(yr)], "in_test": yr in use_years and adjudicated,
                           "means": {str(k): (float(yy[qq == k].mean()) if (qq == k).any() else None) for k in range(5)}}
        if yr in use_years:
            signs.append(bool(enough and d is not None and res["diff"] is not None and d * res["diff"] > 0))
    res.update({"feature": f, "target": target, "adjudicated": adjudicated, "years_used": use_years, "share_by_year": share, "yearly": yearly,
                "signs_consistent": bool(len(signs) > 0 and all(signs)), "n_years_same_sign": int(sum(signs))})
    if with_ref:
        mr = ctx.mask(ctx.ref, H) & np.isfinite(y)
        r = tb_test(ctx.close_ms[mr], y[mr], q[mr], ctx.ref.start_ms, n_boot, seed + 7)
        first = ctx.close_ms[mr & (q >= 0)]
        r["first_available"] = fmt(first[0]) if len(first) else None
        res["reference"] = r
    return res


def verdicts(rows, cfg):
    """rows：每個特徵的主要結果。多重檢定校正只在「作裁定」的特徵之間做。"""
    c = cfg["census"]
    fam = [r for r in rows if r["adjudicated"] and r["p"] is not None]
    rej, adj = bh([r["p"] for r in fam], c["bh_level"])
    for r in rows:
        r["bh_significant"], r["p_adjusted"], r["verdict"] = None, None, "不作裁定"
    for r, a, b in zip(fam, rej, adj):
        r["bh_significant"], r["p_adjusted"] = bool(a), float(b)
        if a and r["signs_consistent"]:
            r["verdict"] = "通過"
        elif (not a) and r["p"] < c["raw_alpha"] and r["signs_consistent"]:
            r["verdict"] = "值得追蹤"
        else:
            r["verdict"] = "未通過"
    return {"family_size": len(fam), "n_pass": sum(r["verdict"] == "通過" for r in rows), "n_watch": sum(r["verdict"] == "值得追蹤" for r in rows),
            "n_bh_significant": int(sum(bool(r["bh_significant"]) for r in rows))}


def census(ctx, targets=None, **kw):
    targets = list(ctx.hz) if targets is None else targets
    out = {t: [one_feature(ctx, f, i, t, **kw) for i, f in enumerate(NAMES)] for t in targets}
    summ = {t: verdicts(out[t], ctx.cfg) for t in targets}
    return out, summ


def shuffled_outcomes(ctx, seed):
    """打亂測試：把測試期的逐小時報酬以「週」為單位整塊換位置（不放回），再重算「接下來 24 小時報酬」。特徵留在原位。"""
    R = ctx.R.copy()
    m = (ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)
    pos = np.flatnonzero(m)
    w = (ctx.close_ms[pos] - ctx.test.start_ms) // WEEK_MS
    full = [pos[w == k] for k in np.unique(w) if (w == k).sum() == 168]
    perm = np.random.default_rng(seed).permutation(len(full))
    src = np.concatenate([full[k] for k in perm])
    R[np.concatenate(full)] = ctx.R[src]
    return outcomes_from_R(R, {"ret24": ctx.hz["ret24"]})


def corr_matrix(ctx):
    P = ctx.F[[f"p_{f}" for f in NAMES]]
    m = (ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)
    C = P[m].corr(method="spearman", min_periods=24 * 90)
    C.index = C.columns = NAMES
    return C
