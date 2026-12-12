"""第 6 輪：8 個訂單簿特徵與普查檢定。沒有模型、沒有打法、沒有需要訓練的東西。
檢定程式沿用第 3 輪（tb_test、bh）；特徵標準化方式相同（過去 180 天排名百分位 → 固定五等分）。"""
import numpy as np
import pandas as pd

from cm import rolling as RW
from cm.costs import interval_returns, make_bars
from cm.scoring import Period
from cm.timeutil import DAY_MS, KLINE_BUFFER_MS, WEEK_MS, fmt, to_ms
from experiments.sensor_r3.census import bh, outcomes_from_R, tb_test
from experiments.sensor_r3.features import quintile
from experiments.state_r1_v2.features import hourly_grid

FEATURES = [
    ("imb_near", "近端掛單失衡"),
    ("imb_far", "遠端掛單失衡"),
    ("imb_gap", "近遠失衡差"),
    ("depth_lvl", "近端總掛單金額（÷ 過去 30 天中位數）"),
    ("depth_chg24", "近端總掛單金額的 24 小時變化"),
    ("imb_chg24", "近端掛單失衡的 24 小時變化"),
    ("depth_turn", "掛單厚度相對成交"),
    ("spread", "買賣價差"),
]
NAMES = [f[0] for f in FEATURES]
DEPTH = NAMES[:7]


def load_tables(acc, symbol="BTCUSDT"):
    return {"k": acc.klines(symbol), "bd": acc.table("book_depth_1h", symbol), "sp": acc.table("spread_1h", symbol)}


def as_of_tables(tb, t):
    return {k: v[v["available_time_ms"] <= int(t)].reset_index(drop=True) for k, v in tb.items()}


def _on_grid(table, cols, grid):
    """每小時表（可得時間 = 該小時結束）對到決定時點（該小時結束 + 5 秒）；沒有的小時留空。"""
    t = table.drop_duplicates("available_time_ms")
    t = t.set_index(t["available_time_ms"].values + KLINE_BUFFER_MS)
    return t[cols].reindex(grid)


def raw_features(tb, fc):
    g = hourly_grid(tb["k"])
    grid = g.index.values
    have = g["close"].notna().values
    bd = _on_grid(tb["bd"], ["n_snap", "imb_near", "imb_far", "tot_near"], grid)
    ok = bd["n_snap"] >= fc["snap_min_frac"] * fc["snap_expected_per_hour"]
    imb1, imb5, tot = bd["imb_near"].where(ok), bd["imb_far"].where(ok), bd["tot_near"].where(ok)
    raw = pd.DataFrame(index=g.index)
    raw["imb_near"] = imb1
    raw["imb_far"] = imb5
    raw["imb_gap"] = imb1 - imb5
    W = fc["median_hours"]
    raw["depth_lvl"] = tot / tot.rolling(W, min_periods=RW.min_obs(W)).median()
    raw["depth_chg24"] = tot / tot.shift(fc["chg_hours"])
    raw["imb_chg24"] = imb1 - imb1.shift(fc["chg_hours"])
    raw["depth_turn"] = tot / RW.rsum(g["quote_volume"].astype(float), fc["turnover_hours"])
    sp = _on_grid(tb["sp"], ["spread", "n_minutes"], grid)
    raw["spread"] = sp["spread"].where(sp["n_minutes"] >= fc["spread_min_minutes"])
    raw[~have] = np.nan
    return raw[NAMES]


def build_features(tb, fc):
    raw = raw_features(tb, fc)
    W, M = fc["rank_hours"], int(round(fc["rank_min_frac"] * fc["rank_hours"]))
    roll = raw.rolling(W, min_periods=M)
    pct = ((roll.rank() - 0.5) / roll.count()).where(raw.notna())
    out = pd.DataFrame(index=raw.index)
    for c in NAMES:
        out[f"raw_{c}"] = raw[c]
        out[f"p_{c}"] = pct[c]
    return out


class Ctx:
    def __init__(self, tb, cfg):
        self.cfg, self.tb = cfg, tb
        self.F = build_features(tb, cfg["features"])
        self.idx = self.F.index.values
        self.close_ms = self.idx - KLINE_BUFFER_MS
        self.R = interval_returns(make_bars(tb["k"])).reindex(self.F.index).values
        c = cfg["census"]
        self.hz = dict(c["outcomes"])
        self.Y = outcomes_from_R(self.R, self.hz)
        self.test = Period("test", to_ms(c["test"][0]), to_ms(c["test"][1]) + DAY_MS)
        self.year_of = pd.to_datetime(self.close_ms, unit="ms").year.values
        self.years = list(range(int(c["test"][0][:4]), int(c["test"][1][:4]) + 1))
        self.Q = {f: quintile(self.F[f"p_{f}"].values) for f in NAMES}
        # 分段：檢定期間內每個日曆年度一段；不滿一年的也算，但至少要 segment_min_months 個月
        self.segments = []
        for y in self.years:
            a, b = max(self.test.start_ms, to_ms(f"{y}-01-01")), min(self.test.end_ms, to_ms(f"{y + 1}-01-01"))
            if (b - a) / DAY_MS >= c["segment_min_months"] * 30:
                self.segments.append(y)
        hours_in_year = {y: (to_ms(f"{y + 1}-01-01") - to_ms(f"{y}-01-01")) // 3_600_000 for y in self.years}
        self.complete_years = {f: [y for y in self.years if (((self.Q[f] >= 0) & (self.year_of == y) & (self.close_ms >= self.test.start_ms)
                                                              & (self.close_ms < self.test.end_ms)).sum() / hours_in_year[y]) >= c["year_min_share"]] for f in NAMES}

    def mask(self, H):
        return self.test.mask(self.idx, H + 1)


def one(ctx, f, fi, target, Y=None, n_boot=None):
    c = ctx.cfg["census"]
    H = ctx.hz[target]
    y = (ctx.Y if Y is None else Y)[target]
    q = ctx.Q[f]
    n_boot = c["n_boot"] if n_boot is None else n_boot
    seed = ctx.cfg["seed"] + 31 * fi + list(ctx.hz).index(target)
    sel = ctx.mask(H) & np.isfinite(y)
    res = tb_test(ctx.close_ms[sel], y[sel], q[sel], ctx.test.start_ms, n_boot, seed)
    seg, signs = {}, []
    for yr in ctx.years:
        my = sel & (ctx.year_of == yr)
        qq, yy = q[my], y[my]
        nh, nl = int((qq == 4).sum()), int((qq == 0).sum())
        d = float(yy[qq == 4].mean() - yy[qq == 0].mean()) if min(nh, nl) > 0 else None
        seg[str(yr)] = {"diff": d, "hours_high": nh, "hours_low": nl, "share_available": float((qq >= 0).mean()) if my.any() else 0.0,
                        "is_segment": yr in ctx.segments,
                        "means": {str(k): (float(yy[qq == k].mean()) if (qq == k).any() else None) for k in range(5)}}
        if yr in ctx.segments:
            signs.append(bool(min(nh, nl) >= c["min_group_hours_per_segment"] and d is not None and res["diff"] is not None and d * res["diff"] > 0))
    # 特徵 1 ～ 7（來源 1）一律作裁定；買賣價差（來源 2）要有兩個完整年度才作裁定
    adjudicated = bool(res["p"] is not None and (f in DEPTH or len(ctx.complete_years[f]) >= 2))
    first = ctx.close_ms[sel & (q >= 0)]
    res.update({"feature": f, "target": target, "adjudicated": adjudicated, "segments": seg, "signs_consistent": bool(signs and all(signs)),
                "share_available": float((q[sel] >= 0).mean()) if sel.any() else 0.0, "complete_years": ctx.complete_years[f],
                "first_available": fmt(int(first[0])) if len(first) else None, "last_available": fmt(int(first[-1])) if len(first) else None})
    return res


def verdicts(rows, cfg):
    """多重檢定校正：所有「作裁定」的（特徵 × 結果變數）一起做 Benjamini–Hochberg。"""
    c = cfg["census"]
    fam = [r for r in rows if r["adjudicated"]]
    rej, adj = bh([r["p"] for r in fam], c["bh_level"])
    for r in rows:
        r["bh_significant"], r["p_adjusted"], r["verdict"] = None, None, "不作裁定"
    for r, a, b in zip(fam, rej, adj):
        r["bh_significant"], r["p_adjusted"] = bool(a), float(b)
        r["verdict"] = "通過" if (a and r["signs_consistent"]) else ("值得追蹤" if ((not a) and r["p"] < c["raw_alpha"] and r["signs_consistent"]) else "未通過")
    return {"family_size": len(fam), "n_pass": sum(r["verdict"] == "通過" for r in rows), "n_watch": sum(r["verdict"] == "值得追蹤" for r in rows),
            "n_bh_significant": int(sum(bool(r["bh_significant"]) for r in rows))}


def census(ctx, Y=None, n_boot=None, with_vol=True):
    main = ctx.cfg["census"]["main_targets"]
    rows = [one(ctx, f, i, t, Y=Y, n_boot=n_boot) for t in main for i, f in enumerate(NAMES)]
    summ = verdicts(rows, ctx.cfg)
    out = {"main": rows, "summary": summ}
    if with_vol:
        vol = [one(ctx, f, i, "vol24", n_boot=n_boot) for i, f in enumerate(NAMES)]
        out["vol24"] = vol
        out["vol24_summary"] = verdicts(vol, ctx.cfg)
    return out


def shuffled_outcomes(ctx, seed):
    """打亂測試：檢定期間的逐小時報酬以「週」為單位整塊換位置（不放回），再重算三個結果變數。特徵留在原位。"""
    R = ctx.R.copy()
    m = (ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)
    pos = np.flatnonzero(m)
    w = (ctx.close_ms[pos] - ctx.test.start_ms) // WEEK_MS
    full = [pos[w == k] for k in np.unique(w) if (w == k).sum() == 168]
    perm = np.random.default_rng(seed).permutation(len(full))
    R[np.concatenate(full)] = ctx.R[np.concatenate([full[k] for k in perm])]
    return outcomes_from_R(R, {t: ctx.hz[t] for t in ctx.cfg["census"]["main_targets"]})


def corr(ctx, F3=None):
    m = (ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)
    P = ctx.F.loc[m, [f"p_{f}" for f in NAMES]]
    P.columns = NAMES
    out = {"within": P.corr(method="spearman", min_periods=24 * 60)}
    if F3 is not None:
        P3 = F3.reindex(ctx.F.index).loc[m, [c for c in F3.columns if c.startswith("p_")]]
        P3.columns = [c[2:] for c in P3.columns]
        out["with_round3"] = pd.DataFrame({b: [P[a].corr(P3[b], method="spearman", min_periods=24 * 60) for a in NAMES] for b in P3.columns}, index=NAMES)
    return out
