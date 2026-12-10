"""第 4 輪的特徵、結果與檢定。沒有模型、沒有需要訓練的東西。
特徵定義與第 3 輪完全相同（T = 主動買賣量差 24 小時；L = 全體帳戶多空比），各幣用自己的資料算。"""
import json

import numpy as np
import pandas as pd

from cm import rolling as RW
from cm.costs import FEE, SLIP, interval_returns, make_bars
from cm.scoring import Period, boot_weights
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, to_ms
from experiments.confirm_r4.universe import LIST
from experiments.sensor_r3.census import bh
from experiments.sensor_r3.features import _latest, quintile
from experiments.state_r1_v2.features import hourly_grid

FEATS = ["T", "L"]
EMPTY_M = pd.DataFrame({"event_time_ms": np.zeros(0, "int64"), "available_time_ms": np.zeros(0, "int64"), "all_acct_ratio": np.zeros(0)})


# ---------- 特徵 ----------
def coin_features(k, m, fc):
    """一個幣：k = 1 小時 K 線表，m = 全體帳戶多空比表（可為空）。回傳 raw_T, p_T, raw_L, p_L；索引 = 決定時點（收盤 + 5 秒）。"""
    cols = ["raw_T", "p_T", "raw_L", "p_L"]
    if len(k) == 0:
        return pd.DataFrame(columns=cols, dtype=float)
    g = hourly_grid(k)
    grid = g.index.values
    have = g["close"].notna().values
    vol = g["volume"].astype(float)
    imb = 2 * g["taker_buy_volume"].astype(float) - vol
    h = fc["tbi_hours"]
    raw = pd.DataFrame(index=g.index)
    raw["T"] = RW.rmean(imb, h) / RW.rmean(vol, h)
    mt = (EMPTY_M if m is None else m).copy()
    mt["all_acct_ratio"] = mt["all_acct_ratio"].where(mt["all_acct_ratio"] > 0)
    raw["L"] = _latest(mt, ["all_acct_ratio"], grid, fc["metrics_max_age_minutes"] * 60_000)["all_acct_ratio"].values
    raw[~have] = np.nan
    W, M = fc["rank_hours"], int(round(fc["rank_min_frac"] * fc["rank_hours"]))
    roll = raw.rolling(W, min_periods=M)
    pct = ((roll.rank() - 0.5) / roll.count()).where(raw.notna())
    out = pd.DataFrame(index=g.index)
    for c in FEATS:
        out[f"raw_{c}"] = raw[c]
        out[f"p_{c}"] = pct[c]
    return out[cols]


def as_of(df, t):
    return df[df["available_time_ms"] <= int(t)].reset_index(drop=True)


def wide_outcome(R, H):
    """R[列, 幣] = 決定時點之後那一個小時的報酬。接下來 H 小時報酬 = 連乘；任何一小時缺 → 不可用。"""
    s = pd.DataFrame(np.log1p(R))
    return np.expm1(s.rolling(H, min_periods=H).sum().shift(-(H - 1))).values


# ---------- 資料 ----------
class Data:
    def __init__(self, acc, cfg, with_spot=True):
        self.cfg = cfg
        u = json.loads(LIST.read_text())
        self.fixed = list(u["fixed"])
        self.months = [(to_ms(m["month"] + "-01"), list(m["symbols"])) for m in u["dynamic_monthly"]]
        self.coins = sorted(set(self.fixed) | {s for _, ss in self.months for s in ss})
        self.ci = {s: i for i, s in enumerate(self.coins)}
        self.acc = acc
        kb = acc.klines("BTCUSDT")
        g = hourly_grid(kb)
        self.idx = g.index.values                       # 共同時間軸 = BTC 的每小時決定時點
        self.close_ms = self.idx - KLINE_BUFFER_MS
        n, nc = len(self.idx), len(self.coins)
        self.tabs = {}
        self.X = {f"{a}_{f}": np.full((n, nc), np.nan) for a in ("raw", "p") for f in FEATS}
        self.R = np.full((n, nc), np.nan)
        self.OP = np.full((n, nc), np.nan)              # OP[列] = 在該決定時點「剛收盤那根」的開盤價
        self.FUND = {}
        self.no_table = {"lsr": [], "funding": []}
        for s in self.coins:
            k, m, f = self.load(s)
            self.tabs[s] = (k, m)
            F = coin_features(k, m, cfg["features"]).reindex(self.idx)
            j = self.ci[s]
            for c in F.columns:
                self.X[c][:, j] = F[c].values
            bars = make_bars(k)
            self.R[:, j] = interval_returns(bars).reindex(self.idx).values
            self.OP[:, j] = bars["open"].reindex(self.idx).values
            self.FUND[s] = f
        self.hz = dict(cfg["test"]["outcomes"])
        self.Y = {t: wide_outcome(self.R, H) for t, H in self.hz.items()}
        p = cfg["test"]["period"]
        self.test = Period("test", to_ms(p[0]), to_ms(p[1]) + DAY_MS)
        self.years = list(range(int(p[0][:4]), int(p[1][:4]) + 1))
        self.year_of = pd.to_datetime(self.close_ms, unit="ms").year.values
        self.hour_of = pd.to_datetime(self.close_ms, unit="ms").hour.values
        # 動態名單：每個月的成員（從該月第一天 00:00 UTC 收盤的決定時點起，到下個月的同一時點之前）
        self.MEM = np.zeros((n, nc), bool)
        for a, (st, ss) in enumerate(self.months):
            en = self.months[a + 1][0] if a + 1 < len(self.months) else self.close_ms[-1] + 1
            rows = (self.close_ms >= st) & (self.close_ms < en)
            self.MEM[np.ix_(rows, [self.ci[s] for s in ss])] = True
        self.spot = {}
        if with_spot:
            for s in self.fixed:
                try:
                    ks = acc.table("spot_klines_1h_multi", s)
                except FileNotFoundError:
                    continue
                self.spot[s] = coin_features(ks, None, cfg["features"]).reindex(self.idx)["p_T"].values

    def load(self, s):
        acc = self.acc
        if s == "BTCUSDT":
            return acc.klines(s), acc.table("metrics_5m", s)[["event_time_ms", "available_time_ms", "all_acct_ratio"]], acc.funding(s)
        k = acc.table("um_klines_1h_multi", s)
        try:
            m = acc.table("lsr_5m", s)
        except FileNotFoundError:
            m = EMPTY_M
            self.no_table["lsr"].append(s)
        try:
            f = acc.table("funding_multi", s)
        except FileNotFoundError:
            f = None
            self.no_table["funding"].append(s)
        return k, m, f

    def mask(self, H):
        return self.test.mask(self.idx, H + 1)


# ---------- 確認甲：換幣重驗 ----------
def pooled_test(items, t0, n_boot, seed, hi=4, lo=0):
    """items：每個幣一組 (close_ms, y, q)。檢定量 = 各幣「最高組平均 − 最低組平均」的平均。
    「特徵與結果無關」的假設下：組別留在原位，把結果以「週」為單位整塊重抽（放回）蓋上去；同一週所有幣一起抽。雙尾。"""
    nW = max(int(((c - t0) // WEEK_MS).max()) + 1 for c, _, _ in items if len(c))
    draws = np.random.default_rng(seed).integers(0, nW, size=(n_boot, nW))
    ar = np.arange(nW)[None, :]
    obs, boots = [], []
    for close_ms, y, q in items:
        if not ((q == hi).any() and (q == lo).any()):
            obs.append(np.nan)
            continue
        w = ((close_ms - t0) // WEEK_MS).astype(int)
        h = (((close_ms - t0) % WEEK_MS) // HOUR_MS).astype(int)
        Y, V = np.zeros((nW, 168)), np.zeros((nW, 168))
        Y[w, h], V[w, h] = y, 1.0
        m = []
        for k in (hi, lo):
            I = np.zeros((nW, 168))
            I[w[q == k], h[q == k]] = 1.0
            A, C = I @ Y.T, I @ V.T
            with np.errstate(divide="ignore", invalid="ignore"):
                m.append(A[ar, draws].sum(axis=1) / C[ar, draws].sum(axis=1))
        obs.append(float(y[q == hi].mean() - y[q == lo].mean()))
        boots.append(m[0] - m[1])
    obs = np.array(obs)
    if not np.isfinite(obs).any():
        return {"diff": None, "p": None, "per_item": obs.tolist(), "n_weeks": nW}
    T = float(np.nanmean(obs))
    with np.errstate(invalid="ignore"):
        Tb = np.nanmean(np.vstack(boots), axis=0)
    ok = np.isfinite(Tb)
    return {"diff": T, "p": float((1 + (np.abs(Tb[ok]) >= abs(T) - 1e-15).sum()) / (ok.sum() + 1)), "null_sd": float(Tb[ok].std()),
            "per_item": [None if not np.isfinite(x) else float(x) for x in obs], "n_weeks": nW, "n_items": int(np.isfinite(obs).sum())}


def test_A(D, f, target, Q=None, Y=None, n_boot=None, seed_off=0, per_coin=True):
    c = D.cfg["test"]
    H = D.hz[target]
    Yw = D.Y[target] if Y is None else Y
    n_boot = c["n_boot"] if n_boot is None else n_boot
    seed = D.cfg["seed"] + seed_off
    period = D.mask(H)
    coins = D.fixed
    q = {s: (quintile(D.X[f"p_{f}"][:, D.ci[s]]) if Q is None else Q[s]) for s in coins}
    y = {s: Yw[:, D.ci[s]] for s in coins}
    base = {s: period & np.isfinite(y[s]) for s in coins}
    share, complete = {}, []
    for yr in D.years:
        num = sum(int((q[s][base[s] & (D.year_of == yr)] >= 0).sum()) for s in coins)
        den = sum(int((base[s] & (D.year_of == yr)).sum()) for s in coins)
        share[str(yr)] = num / den if den else 0.0
        if share[str(yr)] >= c["year_min_share"]:
            complete.append(yr)
    adjudicated = len(complete) >= 2
    use = complete if adjudicated else D.years
    t0 = to_ms(f"{min(use)}-01-01")
    items = []
    for s in coins:
        sel = base[s] & np.isin(D.year_of, use)
        items.append((D.close_ms[sel], y[s][sel], q[s][sel]))
    res = pooled_test(items, t0, n_boot, seed)
    yearly = {}
    for yr in D.years:
        ds = {}
        for s in coins:
            my = base[s] & (D.year_of == yr)
            qq, yy = q[s][my], y[s][my]
            if min((qq == 4).sum(), (qq == 0).sum()) >= c["min_group_hours_per_year"]:
                ds[s] = float(yy[qq == 4].mean() - yy[qq == 0].mean())
        yearly[str(yr)] = {"diff": float(np.mean(list(ds.values()))) if ds else None, "n_coins": len(ds), "share_available": share[str(yr)],
                           "in_test": bool(adjudicated and yr in use), "per_coin": ds}
    res.update({"test": "A", "feature": f, "target": target, "adjudicated": adjudicated, "years_used": use, "share_by_year": share, "yearly": yearly,
                "hours": int(sum((it[2] >= 0).sum() for it in items))})
    if per_coin:
        from experiments.sensor_r3.census import tb_test
        pc = {}
        for i, (s, it) in enumerate(zip(coins, items)):
            if len(it[0]) == 0 or not ((it[2] == 4).any() and (it[2] == 0).any()):
                pc[s] = {"diff": None, "p": None, "hours": int((it[2] >= 0).sum())}
                continue
            r = tb_test(it[0], it[1], it[2], t0, n_boot, seed + 1000 + i)
            pc[s] = {"diff": r["diff"], "p": r["p"], "hours": r["n_hours"], "means": r["means"],
                     "yearly": {yr: yearly[yr]["per_coin"].get(s) for yr in yearly}}
        res["per_coin"] = pc
    return res


# ---------- 確認乙：幣與幣之間比 ----------
def cross_points(D, f, Yw, rows):
    """每個時點：名單內該特徵有值的幣依原始值排序，最高五分之一與最低五分之一，各自等權平均後續報酬，相減。
    回傳 (差距序列, 狀態)；狀態：0 = 有結果，1 = 有值的幣少於門檻（略過），2 = 某一組沒有任何幣有後續報酬（略過）。"""
    X = D.X[f"raw_{f}"]
    mv = D.cfg["cross"]["min_valid"]
    d = np.full(len(rows), np.nan)
    st = np.zeros(len(rows), int)
    nval = np.zeros(len(rows), int)
    for a, i in enumerate(rows):
        cols = np.flatnonzero(D.MEM[i] & np.isfinite(X[i]))
        nval[a] = len(cols)
        if len(cols) < mv:
            st[a] = 1
            continue
        order = cols[np.argsort(X[i, cols], kind="stable")]
        k = len(cols) // 5
        yl, yh = Yw[i, order[:k]], Yw[i, order[-k:]]
        if not (np.isfinite(yl).any() and np.isfinite(yh).any()):
            st[a] = 2
            continue
        d[a] = np.nanmean(yh) - np.nanmean(yl)
    return d, st, nval


def mean_test(close_ms, d, t0, n_boot, seed):
    """差距的時間平均是否不為 0：以「週」為單位區塊抽樣；雙尾 p = 抽樣平均偏離實際平均的幅度 ≥ 實際平均絕對值的比例。"""
    codes = ((close_ms - t0) // WEEK_MS).astype(int)
    nW = int(codes.max()) + 1
    W = boot_weights(nW, seed, n_boot)
    S = np.bincount(codes, weights=d, minlength=nW)
    N = np.bincount(codes, minlength=nW).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mb = (W @ S) / (W @ N)
    mb = mb[np.isfinite(mb)]
    m = float(d.mean())
    lo, hi = np.percentile(mb, [2.5, 97.5])
    return {"diff": m, "p": float((1 + (np.abs(mb - m) >= abs(m) - 1e-15).sum()) / (len(mb) + 1)), "ci95": [float(lo), float(hi)],
            "null_sd": float(mb.std()), "n_weeks": int((N > 0).sum()), "n_points": int(len(d))}


def test_B(D, f, target, Y=None, n_boot=None, seed_off=0):
    c = D.cfg["test"]
    H = D.hz[target]
    Yw = D.Y[target] if Y is None else Y
    n_boot = c["n_boot"] if n_boot is None else n_boot
    rows = np.flatnonzero(D.mask(H) & np.isin(D.hour_of, D.cfg["cross"]["hours_utc"]))
    d, st, nval = cross_points(D, f, Yw, rows)
    yr = D.year_of[rows]
    share, complete, yearly = {}, [], {}
    for y in D.years:
        my = yr == y
        share[str(y)] = float((st[my] == 0).mean()) if my.any() else 0.0
        if share[str(y)] >= c["year_min_share"]:
            complete.append(y)
        ok = my & (st == 0)
        yearly[str(y)] = {"diff": float(d[ok].mean()) if ok.sum() >= c["min_points_per_year"] else None, "n_points": int(ok.sum()),
                          "skipped_few_coins": int((st[my] == 1).sum()), "skipped_no_return": int((st[my] == 2).sum()), "share_available": share[str(y)]}
    adjudicated = len(complete) >= 2
    use = complete if adjudicated else D.years
    sel = (st == 0) & np.isin(yr, use)
    res = mean_test(D.close_ms[rows][sel], d[sel], to_ms(f"{min(use)}-01-01"), n_boot, D.cfg["seed"] + seed_off) if sel.any() else {"diff": None, "p": None}
    for y in D.years:
        yearly[str(y)]["in_test"] = bool(adjudicated and y in use)
    res.update({"test": "B", "feature": f, "target": target, "adjudicated": adjudicated, "years_used": use, "share_by_year": share, "yearly": yearly,
                "points_total": int(len(rows)), "skipped_few_coins": int((st == 1).sum()), "skipped_no_return": int((st == 2).sum()),
                "valid_coins_median": float(np.median(nval[st == 0])) if (st == 0).any() else None,
                "valid_coins_min": int(nval[st == 0].min()) if (st == 0).any() else None})
    return res


# ---------- 裁定 ----------
def decide(rows, cfg):
    """四個檢定一起做 Benjamini–Hochberg（只放作裁定的）。確認 = 校正後顯著、方向與第 3 輪相同、檢定年份各年方向一致。"""
    fam = [r for r in rows if r["adjudicated"] and r.get("p") is not None]
    rej, adj = bh([r["p"] for r in fam], cfg["test"]["bh_level"])
    for r in rows:
        exp = cfg["expected_sign"][r["feature"]]
        ys = [r["yearly"][str(y)]["diff"] for y in r["years_used"]]
        r["expected_sign"] = exp
        r["direction_matches_round3"] = bool(r.get("diff") is not None and r["diff"] * exp > 0)
        r["years_same_direction"] = bool(len(ys) > 0 and all(v is not None and v * exp > 0 for v in ys))
        r["bh_significant"], r["p_adjusted"], r["verdict"] = None, None, "不作裁定"
    for r, a, b in zip(fam, rej, adj):
        r["bh_significant"], r["p_adjusted"] = bool(a), float(b)
        r["verdict"] = "確認" if (a and r["direction_matches_round3"] and r["years_same_direction"]) else "未確認"
    return {"family_size": len(fam), "n_confirmed": sum(r["verdict"] == "確認" for r in rows), "n_bh_significant": int(sum(bool(r["bh_significant"]) for r in rows))}


def four_tests(D, target, Y=None, n_boot=None, per_coin=True):
    rows = [test_A(D, "T", target, Y=Y, n_boot=n_boot, seed_off=1, per_coin=per_coin), test_A(D, "L", target, Y=Y, n_boot=n_boot, seed_off=2, per_coin=per_coin),
            test_B(D, "T", target, Y=Y, n_boot=n_boot, seed_off=3), test_B(D, "L", target, Y=Y, n_boot=n_boot, seed_off=4)]
    return rows, decide(rows, D.cfg)


def shuffled_Y(D, seed, target="ret24"):
    """打亂測試：把測試期的逐小時報酬以「週」為單位整塊換位置（不放回；所有幣用同一個換法），再重算後續報酬。特徵留在原位。"""
    R = D.R.copy()
    m = (D.close_ms >= D.test.start_ms) & (D.close_ms < D.test.end_ms)
    pos = np.flatnonzero(m)
    w = (D.close_ms[pos] - D.test.start_ms) // WEEK_MS
    full = [pos[w == k] for k in np.unique(w) if (w == k).sum() == 168]
    perm = np.random.default_rng(seed).permutation(len(full))
    R[np.concatenate(full)] = D.R[np.concatenate([full[k] for k in perm])]
    return wide_outcome(R, D.hz[target])


# ---------- 確認乙的可交易性粗估（參考） ----------
def trade(D, f, direction):
    """每天 00:00 UTC（收盤 + 5 秒）依特徵排序；direction = +1：最高組做多、最低組做空；−1 反過來。
    多方合計 +0.5、空方合計 −0.5（組內等權）；以下一根開盤價成交，持有到隔天同一時點的開盤價。
    成本：手續費 + 滑價依部位變動量計；資金費率照各幣實際費率計。"""
    X = D.X[f"raw_{f}"]
    mv, g = D.cfg["cross"]["min_valid"], D.cfg["trade"]["gross"]
    rows = np.flatnonzero(D.test.mask(D.idx, 25) & (D.hour_of == D.cfg["trade"]["hour_utc"]))
    nc = len(D.coins)
    Wt = np.zeros((len(rows), nc))
    skipped = 0
    for a, i in enumerate(rows):
        cols = np.flatnonzero(D.MEM[i] & np.isfinite(X[i]))
        if len(cols) < mv:
            skipped += 1
            continue
        order = cols[np.argsort(X[i, cols], kind="stable")]
        k = len(cols) // 5
        Wt[a, order[-k:]] += direction * 0.5 * g / k
        Wt[a, order[:k]] -= direction * 0.5 * g / k
    ret = D.OP[rows + 25] / D.OP[rows + 1] - 1                  # 成交價 = 決定時點之後那一根的開盤
    Fd = np.zeros((len(rows), nc))
    t0, t1 = D.idx[rows], D.idx[rows + 24]
    nofund = 0
    for s, j in D.ci.items():
        ft = D.FUND[s]
        held = Wt[:, j] != 0
        if ft is None or len(ft) == 0:
            nofund += int(held.sum())
            continue
        e, v = ft["event_time_ms"].values, ft["funding_rate"].values
        cs = np.concatenate([[0.0], np.cumsum(v)])
        Fd[:, j] = cs[np.searchsorted(e, t1, side="right")] - cs[np.searchsorted(e, t0, side="right")]
    held = Wt != 0
    bad = (held & ~np.isfinite(ret)).any(axis=1)
    gross = np.where(held, Wt * np.where(np.isfinite(ret), ret, 0.0), 0.0).sum(axis=1)
    fund = -(Wt * Fd).sum(axis=1)
    turn = np.abs(np.diff(np.vstack([np.zeros(nc), Wt]), axis=0)).sum(axis=1)
    out = {"days": int(len(rows)), "days_skipped_few_coins": int(skipped), "days_dropped_missing_price": int(bad.sum()),
           "coin_days_without_funding_table": int(nofund), "turnover_per_year": float(turn.mean() * 365 / g)}
    yr = D.year_of[rows]
    def st(x, sel=None):
        x = x[~bad] if sel is None else x[~bad & sel]
        if len(x) < 2:
            return None
        eq = np.cumprod(1 + x)
        return {"ann_return": float(x.mean() * 365), "sharpe": float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else 0.0,
                "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()), "days": int(len(x))}
    for name, mult, withf in (("gross", 0.0, False), ("net", 1.0, True), ("net_cost_x2", 2.0, True)):
        pnl = gross + (fund if withf else 0.0) - mult * (FEE + SLIP) * turn
        out[name] = st(pnl)
        out[name]["by_year"] = {str(y): st(pnl, yr == y) for y in D.years}
    out["cost_per_year"] = float(((FEE + SLIP) * turn).mean() * 365)
    out["funding_per_year"] = float(fund[~bad].mean() * 365)
    return out
