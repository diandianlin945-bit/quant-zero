"""狀態層第 2 輪的評分流程（規格 3.2 ~ 3.7）。全部建在共用地基 cm/（v1.1）之上。
逐年前推：每個回合的模型、對照表、所有估計值只用該回合的訓練資料，凍結後套到測試年。"""
import numpy as np
import pandas as pd

from cm.costs import FEE, SLIP, backtest, interval_funding, interval_returns, make_bars
from cm.scoring import FAIL, PASS, UNDET, Period, sharpe, sharpe_diff, stats
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, fmt, to_ms
from experiments.state_r1_v2 import methods as M
from experiments.state_r2.features import SETS, build_features, zcols


class Ctx:
    def __init__(self, klines, funding, cfg, rounds_key="rounds", F=None):
        self.cfg, self.k, self.f = cfg, klines, funding
        self.bars = make_bars(klines)
        self.F = build_features(klines, funding, cfg["features"]) if F is None else F
        self.idx = self.F.index.values
        self.close_ms = self.idx - KLINE_BUFFER_MS
        self.n = len(self.idx)
        self.R = interval_returns(self.bars).reindex(self.F.index)              # 每小時未扣成本報酬（下一根開盤 → 再下一根開盤）
        self.FUND = interval_funding(self.bars, funding).reindex(self.F.index)
        self.chk = self.close_ms % DAY_MS == 0                                  # 每天 00:00 UTC 的檢查點
        o = self.bars["open"].reindex(self.F.index)
        H, H2 = cfg["ruler_a"]["fwd_hours"], cfg["ruler_a"]["ref_fwd_hours"]
        self.Y = {"ret24": (o.shift(-(H + 1)) / o.shift(-1) - 1).values, "ret72": (o.shift(-(H2 + 1)) / o.shift(-1) - 1).values,
                  "vol24": np.sqrt((self.R ** 2).rolling(H, min_periods=H).sum().shift(-(H - 1))).values}
        self.HZ = {"ret24": H, "ret72": H2, "vol24": H}
        # 訓練起點 = 特徵全部可用的第一天（地基 2.5 的共同起算日）
        ok = self.F[zcols("F2")].notna().all(axis=1).values
        first = int(self.close_ms[ok][0])
        self.start_ms = first if first % DAY_MS == 0 else (first // DAY_MS + 1) * DAY_MS
        self.rounds = []
        for r in cfg[rounds_key]:
            tr = Period("train", self.start_ms, to_ms(r["train_end"]) + DAY_MS)
            te = Period("test", to_ms(r["test"][0]), to_ms(r["test"][1]) + DAY_MS)
            if te.start_ms - tr.end_ms < 7 * DAY_MS:
                raise ValueError("訓練與測試之間必須至少空 7 天")
            self.rounds.append({"name": r["name"], "train": tr, "test": te, "label": r["test"][0][:4] if r["test"][0][5:] == "01-01" and r["test"][1][5:] == "12-31" else f"{r['test'][0]}～{r['test'][1]}"})
        for a, b in zip(self.rounds[:-1], self.rounds[1:]):
            if a["test"].end_ms != b["test"].start_ms:
                raise ValueError("測試期必須前後相接")
        self.test_all = Period("test_all", self.rounds[0]["test"].start_ms, self.rounds[-1]["test"].end_ms)
        self.round_of = np.full(self.n, -1)
        for i, r in enumerate(self.rounds):
            self.round_of[(self.close_ms >= r["test"].start_ms) & (self.close_ms < r["test"].end_ms)] = i
        self.start_i = int(np.flatnonzero(self.round_of >= 0)[0])               # 測試期第一個決定時點；在這之前所有對象都是空手
        self.mt = self.test_all.mask(self.idx)                                  # 逐小時損益的測試遮罩

    def bt(self, pos, cost_mult=1.0):
        return backtest(pd.Series(pos, index=self.F.index), self.bars, self.f, cost_mult).reindex(self.F.index)


def hourly_grid_index(klines):
    from experiments.state_r1_v2.features import hourly_grid
    return hourly_grid(klines).index


# ---------- 模型與狀態 ----------
def train_round(ctx, ri, workers=4):
    rnd, cfg, out = ctx.rounds[ri], ctx.cfg, {}
    for name, (kind, k, fset) in cfg["methods"].items():
        if kind == "rule":
            out[name] = {"kind": "rule", "k": 4, "fset": fset}
            continue
        cols = zcols(fset)
        ok = ctx.F[cols].notna().all(axis=1).values & rnd["train"].mask(ctx.idx)
        X = ctx.F[cols].values[ok]
        pos = np.flatnonzero(ok)
        cuts = np.flatnonzero(np.diff(pos) != 1)
        lengths = np.diff(np.concatenate([[0], cuts + 1, [len(pos)]])).tolist()
        seed = cfg["seed"] + 100 * ri
        m = M.fit_hmm(X, lengths, k, seed, cfg["n_init"], workers) if kind == "hmm" else M.fit_gmm(X, k, seed, cfg["n_init"])
        m.update({"fset": fset, "n_train": int(len(X))})
        out[name] = m
    return out


def infer(model, F, min_run):
    if model["kind"] == "rule":
        raw = M.states_rule(F["p_abs_trend"].values, F["p_vol24"].values)
    elif model["kind"] == "gmm":
        raw = M.states_gmm(model, F[zcols(model["fset"])].values)
    else:
        raw = M.states_hmm(model, F[zcols(model["fset"])].values)
    return M.debounce(raw, min_run)


def all_states(ctx, models, F=None):
    """models[回合序號][方法] → S[回合序號][方法] = 每小時的狀態（-1 = 不可用）。"""
    F = ctx.F if F is None else F
    return [{n: infer(m, F, ctx.cfg["min_run_hours"]) for n, m in mr.items()} for mr in models]


# ---------- 每天檢查一次的部位 ----------
def hold(desired, chk, start_i, band=0.0):
    """只在檢查點更新部位（與現有部位相差超過 band 才動），其餘時間維持。不可用 → 0。start_i 之前一律空手。"""
    pos, cur = np.zeros(len(desired)), 0.0
    ci = np.flatnonzero(chk)
    ci = ci[ci >= start_i]
    for j, i in enumerate(ci):
        d = desired[i] if np.isfinite(desired[i]) else 0.0
        if abs(d - cur) > band:
            cur = d
        pos[i: (ci[j + 1] if j + 1 < len(ci) else len(pos))] = cur
    return pos


def trend_hold(ret, chk, start_i):
    """慢速趨勢：檢查點上過去報酬為正做多、為負做空、剛好為 0 維持原方向、不可用空手。"""
    pos, cur = np.zeros(len(ret)), 0.0
    ci = np.flatnonzero(chk)
    ci = ci[ci >= start_i]
    for j, i in enumerate(ci):
        r = ret[i]
        cur = 0.0 if not np.isfinite(r) else (1.0 if r > 0 else (-1.0 if r < 0 else cur))
        pos[i: (ci[j + 1] if j + 1 < len(ci) else len(pos))] = cur
    return pos


def perf(b, m):
    """一個對象在一段期間的成績。b：回測表；m：期間遮罩。定義依地基 2.5。"""
    turn = b["pos"].diff().abs().fillna(b["pos"].abs()).values
    ok = m & b["net"].notna().values
    g, f, c, n, p = (b[k].values[ok] for k in ("gross", "funding", "cost", "net", "pos"))
    yrs = max(ok.sum() / 8760.0, 1e-9)
    sn, sg = stats(n), stats(g)
    cost_yr, fund_yr = float(-c.sum() / yrs), float(-f.sum() / yrs)
    return {"hours": int(ok.sum()), "sharpe_net": sn["sharpe"], "sharpe_gross": sg["sharpe"], "sharpe_net_cost_x2": sharpe(n + c),
            "ann_return_net": sn["ann_return"], "ann_return_gross": sg["ann_return"], "total_return_net": sn["total_return"],
            "max_drawdown_net": sn["max_drawdown"], "n_position_changes": int((turn[ok] > 0).sum()),
            "position_changes_per_year": float((turn[ok] > 0).sum() / yrs), "turnover_per_year": float(turn[ok].sum() / yrs),
            "fee_slip_per_year": cost_yr, "funding_per_year": fund_yr,
            "cost_share_of_gross": float((cost_yr + fund_yr) / sg["ann_return"]) if sg["ann_return"] > 0 else None,
            "mean_abs_position": float(np.abs(p).mean()) if len(p) else 0.0, "mean_position": float(p.mean()) if len(p) else 0.0,
            "time_in_market": float((p != 0).mean()) if len(p) else 0.0}


def perf_table(ctx, bts):
    """整段測試期 + 分年。"""
    out = {"all": {k: perf(b, ctx.mt) for k, b in bts.items()}}
    for i, r in enumerate(ctx.rounds):
        out[r["label"]] = {k: perf(b, ctx.mt & (ctx.round_of == i)) for k, b in bts.items()}
    return out


def pnl_df(ctx, bts, col="net"):
    return pd.DataFrame({k: b[col].values[ctx.mt] for k, b in bts.items()}, index=ctx.idx[ctx.mt])


# ---------- 尺甲：資訊檢定 ----------
def perm_test(close_ms, y, g, t0, n_boot, seed):
    """檢定量 = 各組平均的最大值 − 最小值。
    在「狀態與結果無關」的假設下：狀態序列留在原位，把結果以「週」為單位整塊重抽（放回）蓋上去，重算檢定量。"""
    if len(y) == 0:
        return {"stat": 0.0, "p": 1.0, "means": {}, "hours": {}, "n_weeks": 0}
    w = ((close_ms - t0) // WEEK_MS).astype(int)
    h = (((close_ms - t0) % WEEK_MS) // HOUR_MS).astype(int)
    nW = int(w.max()) + 1
    Y, V = np.zeros((nW, 168)), np.zeros((nW, 168))
    Y[w, h], V[w, h] = y, 1.0
    groups = sorted(int(x) for x in np.unique(g))
    means = {k: float(y[g == k].mean()) for k in groups}
    hours = {k: int((g == k).sum()) for k in groups}
    if len(groups) < 2:
        return {"stat": 0.0, "p": 1.0, "means": means, "hours": hours, "n_weeks": nW}
    obs = max(means.values()) - min(means.values())
    draws = np.random.default_rng(seed).integers(0, nW, size=(n_boot, nW))
    ar = np.arange(nW)[None, :]
    bm = []
    for k in groups:
        I = np.zeros((nW, 168))
        I[w[g == k], h[g == k]] = 1.0
        A, C = I @ Y.T, I @ V.T                       # A[位置週, 來源週]
        with np.errstate(divide="ignore", invalid="ignore"):
            bm.append(A[ar, draws].sum(axis=1) / C[ar, draws].sum(axis=1))
    bm = np.array(bm)
    tb = np.nanmax(bm, axis=0) - np.nanmin(bm, axis=0)
    return {"stat": float(obs), "p": float((1 + (tb >= obs - 1e-15).sum()) / (n_boot + 1)), "means": means, "hours": hours, "n_weeks": nW,
            "null_q95": float(np.quantile(tb, 0.95))}


def ruler_a(ctx, S, method, target):
    """target：'ret24'（主要）、'vol24'（確認用）、'ret72'（參考）。
    跨回合的對齊：每個回合的狀態先依「訓練期該結果的平均」由低到高排名，三個測試年依名次合併分組。"""
    ra, H = ctx.cfg["ruler_a"], ctx.HZ[target]
    y = ctx.Y[target]
    m_all = ctx.test_all.mask(ctx.idx, H) & np.isfinite(y)
    g = np.full(ctx.n, -1)
    yearly, n_unranked = [], 0
    for ri, rnd in enumerate(ctx.rounds):
        st = S[ri][method]
        tr = rnd["train"].mask(ctx.idx, H) & np.isfinite(y) & (st >= 0)
        k = ctx.cfg["methods"][method][1]
        tm = {s: float(y[tr & (st == s)].mean()) for s in range(k) if (tr & (st == s)).any()}
        order = sorted(tm, key=lambda s: tm[s])
        te = m_all & (ctx.round_of == ri)
        for rank, s in enumerate(order):
            g[te & (st == s)] = rank
        n_unranked += int((te & (st >= 0) & ~np.isin(st, order)).sum())
        hi, lo = order[-1], order[0]
        nh, nl = int((te & (st == hi)).sum()), int((te & (st == lo)).sum())
        mh = float(y[te & (st == hi)].mean()) if nh else float("nan")
        ml = float(y[te & (st == lo)].mean()) if nl else float("nan")
        cons = bool(min(nh, nl) >= ra["min_hours_per_year"] and mh > ml)
        sel = te & (st >= 0)
        py = perm_test(ctx.close_ms[sel], y[sel], st[sel], rnd["test"].start_ms, ra["n_boot"], ctx.cfg["seed"] + 7 + ri)
        yearly.append({"year": rnd["label"], "train_means": {str(s): v for s, v in tm.items()}, "train_high_state": int(hi), "train_low_state": int(lo),
                       "test_mean_high": mh, "test_mean_low": ml, "test_hours_high": nh, "test_hours_low": nl, "consistent": cons,
                       "test_means": {str(s): v for s, v in py["means"].items()}, "test_hours": {str(s): v for s, v in py["hours"].items()},
                       "p_year_alone": py["p"], "stat_year_alone": py["stat"]})
    sel = m_all & (g >= 0)
    res = perm_test(ctx.close_ms[sel], y[sel], g[sel], ctx.test_all.start_ms, ra["n_boot"], ctx.cfg["seed"] + 3)
    # 參考（不作裁定）：編號照模型原樣合併
    gn = np.full(ctx.n, -1)
    for ri in range(len(ctx.rounds)):
        te = m_all & (ctx.round_of == ri)
        gn[te] = S[ri][method][te]
    seln = m_all & (gn >= 0)
    nat = perm_test(ctx.close_ms[seln], y[seln], gn[seln], ctx.test_all.start_ms, ra["n_boot"], ctx.cfg["seed"] + 3)
    n_cons = sum(v["consistent"] for v in yearly)
    need = min(2, len(ctx.rounds))
    ok = bool(res["p"] < ra["alpha"] and n_cons >= need)
    return {"target": target, "stat": res["stat"], "p": res["p"], "null_q95": res.get("null_q95"), "n_weeks": res["n_weeks"],
            "rank_means": {str(k): v for k, v in res["means"].items()}, "rank_hours": {str(k): v for k, v in res["hours"].items()},
            "n_consistent_years": int(n_cons), "years_needed": need, "yearly": yearly, "hours_unranked": n_unranked,
            "ref_natural_labels": {"p": nat["p"], "stat": nat["stat"], "means": {str(k): v for k, v in nat["means"].items()},
                                   "hours": {str(k): v for k, v in nat["hours"].items()}},
            "verdict": PASS if ok else FAIL}


# ---------- 尺乙：用狀態調整部位大小 ----------
def calibrate(x, cap):
    """找目標波動 c，使 min(c / x, cap) 的平均 = 1。"""
    lo, hi = 0.0, cap * float(np.max(x))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.minimum(mid / x, cap).mean() < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ruler_b(ctx, S, F=None):
    F = ctx.F if F is None else F
    rb, cap = ctx.cfg["ruler_b"], ctx.cfg["ruler_b"]["cap"]
    methods = list(ctx.cfg["methods"])
    des = {"z0": np.ones(ctx.n), "z1": np.full(ctx.n, np.nan), **{m: np.full(ctx.n, np.nan) for m in methods}}
    params = []
    v30, yv = F["vol720"].values, ctx.Y["vol24"]
    for ri, rnd in enumerate(ctx.rounds):
        trc = ctx.chk & rnd["train"].mask(ctx.idx)
        te = ctx.round_of == ri
        c1 = calibrate(v30[trc & np.isfinite(v30)], cap)
        des["z1"][te] = np.clip(c1 / v30[te], 0, cap)
        p = {"round": rnd["name"], "year": rnd["label"], "target_vol_z1": float(c1), "methods": {}}
        trv = rnd["train"].mask(ctx.idx, ctx.HZ["vol24"]) & np.isfinite(yv)
        for m in methods:
            st = S[ri][m]
            k = ctx.cfg["methods"][m][1]
            ev = np.array([yv[trv & (st == s)].mean() if (trv & (st == s)).any() else np.nan for s in range(k)])
            x = np.where(st >= 0, ev[np.clip(st, 0, k - 1)], np.nan)             # 當下狀態的預期波動
            c2 = calibrate(x[trc & np.isfinite(x)], cap)
            des[m][te] = np.clip(c2 / x[te], 0, cap)
            p["methods"][m] = {"target_vol": float(c2), "expected_vol_by_state": [None if not np.isfinite(v) else float(v) for v in ev],
                               "multiplier_by_state": [None if not np.isfinite(v) else float(min(c2 / v, cap)) for v in ev]}
        params.append(p)
    bts = {k: ctx.bt(hold(d, ctx.chk, ctx.start_i, 0.0 if k == "z0" else rb["band"])) for k, d in des.items()}
    pn = pnl_df(ctx, bts)
    seed = ctx.cfg["seed"]
    res = {"params": params, "perf": perf_table(ctx, bts), "z1_vs_z0": sharpe_diff(pn, "z1", "z0", seed), "methods": {}}
    for m in methods:
        d1, d0 = sharpe_diff(pn, m, "z1", seed), sharpe_diff(pn, m, "z0", seed)
        higher = d1["diff"] > 0 and d0["diff"] > 0
        v = FAIL if not higher else (PASS if np.isfinite(d1["ci95"][0]) and d1["ci95"][0] > 0 else UNDET)
        res["methods"][m] = {"sharpe": d1["a"], "vs_z1": d1, "vs_z0": d0, "verdict": v}
    return res, bts


# ---------- 尺丙：慢速趨勢的進出場 ----------
def markov_in_out(n, T, p_in, flip_rate, rng):
    """隨機的「在場 / 空手」序列：在場比例 p_in、每個檢查點的換手率 flip_rate（與被比較的方法相同的黏性）。"""
    if p_in <= 0 or p_in >= 1:
        return np.full((n, T), p_in >= 1)
    s = min(flip_rate / (2 * p_in * (1 - p_in)), 1.0)
    a, b = p_in * s, (1 - p_in) * s                    # 空手→在場、在場→空手 的機率
    u = rng.random((n, T))
    x = np.zeros((n, T), dtype=bool)
    x[:, 0] = u[:, 0] < p_in
    for t in range(1, T):
        x[:, t] = np.where(x[:, t - 1], u[:, t] >= b, u[:, t] < a)
    return x


def fast_net(pos, r, fnd, cost_mult=1.0):
    """pos：(抽樣數, 小時數)，第 0 欄之前視為空手。與 cm.costs.backtest 同一公式。"""
    turn = np.abs(np.diff(pos, axis=1, prepend=0.0))
    return pos * r - pos * fnd - cost_mult * (FEE + SLIP) * turn


def _sharpe_rows(x):
    sd = x.std(axis=1)
    return np.where(sd > 1e-12, x.mean(axis=1) / np.where(sd > 1e-12, sd, 1.0) * np.sqrt(8760), 0.0)


def ruler_c(ctx, S, H, F=None, with_random=True):
    F = ctx.F if F is None else F
    rc = ctx.cfg["ruler_c"]
    methods = list(ctx.cfg["methods"])
    ret = F[f"ret{H}"].values
    net_full = ctx.bt(trend_hold(ret, ctx.chk, 0))["net"].values          # 全期間的「一直跟」，只用來在訓練期估對照表
    pos_tr = trend_hold(ret, ctx.chk, ctx.start_i)
    bts = {"trend": ctx.bt(pos_tr), "bh": ctx.bt(hold(np.ones(ctx.n), ctx.chk, ctx.start_i))}
    tables, inm = [], {}
    for m in methods:
        flag = np.zeros(ctx.n, dtype=bool)
        for ri, rnd in enumerate(ctx.rounds):
            st = S[ri][m]
            tr = rnd["train"].mask(ctx.idx) & np.isfinite(net_full)
            k = ctx.cfg["methods"][m][1]
            row = {"round": rnd["name"], "year": rnd["label"], "method": m, "states": {}}
            follow = np.zeros(k, dtype=bool)
            for s in range(k):
                sel = tr & (st == s)
                hrs = int(sel.sum())
                mean = float(net_full[sel].mean()) if hrs else 0.0
                follow[s] = hrs >= rc["table_min_hours"] and mean > 0
                row["states"][str(s)] = {"hours": hrs, "mean_net_bp": 1e4 * mean, "choice": "跟趨勢" if follow[s] else "空手",
                                         "why": "樣本不足 500 小時" if hrs < rc["table_min_hours"] else ("平均為正" if mean > 0 else "平均不是正的")}
            te = ctx.round_of == ri
            flag[te] = (st[te] >= 0) & follow[np.clip(st[te], 0, k - 1)]
            tables.append(row)
        inm[m] = flag
        bts[m] = ctx.bt(hold(np.where(flag, pos_tr, 0.0), ctx.chk, ctx.start_i))
    pn = pnl_df(ctx, bts)
    seed = ctx.cfg["seed"]
    res = {"trend_hours": H, "tables": tables, "perf": perf_table(ctx, bts), "methods": {}}
    ci = np.flatnonzero(ctx.chk & (ctx.round_of >= 0))
    rows = np.arange(ctx.start_i, ctx.n)
    seg = np.searchsorted(ci, rows, side="right") - 1                     # 每個小時屬於第幾個檢查點
    r, fnd = ctx.R.values[rows], ctx.FUND.values[rows]
    okr = ctx.mt[rows] & np.isfinite(r)
    r0 = np.where(np.isfinite(r), r, 0.0)
    for mi, m in enumerate(methods):
        d = sharpe_diff(pn, m, "trend", seed)
        x = inm[m][ci]
        p_in, flip = float(x.mean()), float((x[1:] != x[:-1]).mean())
        out = {"sharpe": d["a"], "vs_trend": d, "time_in_market_at_checks": p_in, "flips_per_check": flip}
        if with_random:
            # 核對：快速算法與地基回測一致
            own = fast_net((x[seg] * pos_tr[rows])[None, :], r0, fnd)[0]
            assert np.allclose(own[okr], bts[m]["net"].values[rows][okr], atol=1e-12)
            rng = np.random.default_rng(seed + 50 + mi)
            fl = flip if flip > 0 else 1.0 / 30
            for key, pi, fr in (("random_half", 0.5, fl), ("random_matched", p_in, fl), ("random_half_iid", 0.5, 0.5)):
                sh = []
                for _ in range(rc["n_random"] // 100):
                    z = markov_in_out(100, len(ci), pi, fr, rng)
                    sh.append(_sharpe_rows(fast_net(z[:, seg] * pos_tr[rows][None, :], r0, fnd)[:, okr]))
                sh = np.concatenate(sh)
                out[key] = {"n": int(len(sh)), "p_in": pi, "flip_rate": fr, "q05": float(np.quantile(sh, 0.05)), "median": float(np.median(sh)),
                            "q95": float(np.quantile(sh, 0.95)), "share_below_switch": float((sh < d["a"]).mean())}
            beat = d["a"] > out["random_half"]["q95"]
            out["beats_random_half_q95"] = bool(beat)
            out["beats_random_matched_q95"] = bool(d["a"] > out["random_matched"]["q95"])
            ci_ok = np.isfinite(d["ci95"][0]) and d["ci95"][0] > 0
            out["verdict"] = FAIL if d["diff"] <= 0 else (PASS if (ci_ok and beat) else UNDET)
        res["methods"][m] = out
    return res, bts


# ---------- 描述 ----------
def durations(st, m):
    s = st[m]
    runs, cur, n = [], None, 0
    for v in s:
        if v == cur:
            n += 1
        else:
            if cur is not None and cur >= 0:
                runs.append((cur, n))
            cur, n = v, 1
    if cur is not None and cur >= 0:
        runs.append((cur, n))
    return runs


def describe(ctx, S, method):
    """每個回合、每個狀態的樣子：統計範圍＝該回合的訓練期 + 測試年。"""
    out = []
    for ri, rnd in enumerate(ctx.rounds):
        st = S[ri][method]
        m = (ctx.close_ms >= rnd["train"].start_ms) & (ctx.close_ms < rnd["test"].end_ms)
        tot = int((m & (st >= 0)).sum())
        runs = durations(st, m)
        te = ctx.round_of == ri
        tr_runs = durations(st, te)
        row = {"round": rnd["name"], "year": rnd["label"], "states": {},
               "duration_median_test_year": float(np.median([n for _, n in tr_runs])) if tr_runs else None}
        for s in range(ctx.cfg["methods"][method][1]):
            sel = m & (st == s)
            if not sel.any():
                continue
            F = ctx.F
            L = [n for v, n in runs if v == s]
            row["states"][str(s)] = {"share": float(sel.sum() / tot), "hours": int(sel.sum()), "share_test_year": float((te & (st == s)).sum() / max((te & (st >= 0)).sum(), 1)),
                                     "vol_hourly_pct": float(100 * F["raw_vol24"].values[sel].mean()), "trend_strength": float(F["raw_trend"].values[sel].mean()),
                                     "abs_trend_strength": float(np.abs(F["raw_trend"].values[sel]).mean()), "funding_pct_per_8h": float(100 * F["raw_fund"].values[sel].mean()),
                                     "volume_heat": float(F["raw_volheat"].values[sel].mean()), "tbi24": float(F["raw_tbi24"].values[sel].mean()),
                                     "tbi72": float(F["raw_tbi72"].values[sel].mean()), "mean_duration_hours": float(np.mean(L)) if L else None}
        out.append(row)
    return out
