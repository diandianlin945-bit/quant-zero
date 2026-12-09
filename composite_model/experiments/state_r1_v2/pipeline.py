"""狀態層第 1 輪 v2 的評分流程（規格 2.4 ~ 2.6）。全部建在共用地基 cm/ 之上。"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cm.costs import make_bars, backtest, interval_returns
from cm.leakcheck import shuffle_klines
from cm.scoring import (make_periods, sharpe, stats, sharpe_diff, group_mean_diffs, verdict_better,
                        PASS, FAIL, UNDET)
from experiments.state_r1_v2 import methods as M
from experiments.state_r1_v2.features import build_features, strategy_position, Z

OPP = ["trend", "rev", "half", "bh"]


class Ctx:
    def __init__(self, klines, funding, cfg, F=None):
        self.cfg, self.k, self.f = cfg, klines, funding
        self.P = make_periods(cfg["periods"])
        self.bars = make_bars(klines)
        self.F = build_features(klines, funding, cfg["features"]) if F is None else F
        self.R = interval_returns(self.bars).reindex(self.F.index)
        self.idx = self.F.index.values


def variants(cfg):
    """回傳 [(代號, 方法名, 追趨勢小時, 逆勢小時, 角色)]。主要 3 個 + 穩健性 16 個。"""
    T, Rv = cfg["strategies"]["main"]["trend"], cfg["strategies"]["main"]["rev"]
    out = [(f"{m}|T{T}|R{Rv}", m, T, Rv, "main") for m in cfg["methods"]["main"]]
    out += [(f"{m}|T{T}|R{Rv}", m, T, Rv, "robust") for m in cfg["methods"]["robust"]]
    for s in cfg["strategies"]["robust"]:
        out += [(f"{m}|T{s['trend']}|R{s['rev']}", m, s["trend"], s["rev"], "robust") for m in cfg["methods"]["main"]]
    return out


# ---------- 訓練與狀態 ----------
def train_models(ctx, names=None, workers=4):
    spec = {**ctx.cfg["methods"]["main"], **ctx.cfg["methods"]["robust"]}
    ok = ctx.F[Z].notna().all(axis=1).values & ctx.P["dev"].mask(ctx.idx)
    X = ctx.F[Z].values[ok]
    pos = np.flatnonzero(ok)                       # 連續片段（中間若有不可用的時點就分段）
    cuts = np.flatnonzero(np.diff(pos) != 1)
    lengths = np.diff(np.concatenate([[0], cuts + 1, [len(pos)]])).tolist()
    models = {}
    for name, (kind, k) in spec.items():
        if names is not None and name not in names:
            continue
        if kind == "rule":
            models[name] = {"kind": "rule", "k": 4}
        elif kind == "hmm":
            models[name] = M.fit_hmm(X, lengths, k, ctx.cfg["seed"], ctx.cfg["n_init"], workers)
        else:
            models[name] = M.fit_gmm(X, k, ctx.cfg["seed"], ctx.cfg["n_init"])
        models[name]["n_train"] = int(len(X))
    return models


def all_states(ctx, models, F=None):
    F = ctx.F if F is None else F
    return pd.DataFrame({n: M.infer(m, F, ctx.cfg["min_run_hours"]) for n, m in models.items()}, index=F.index)


# ---------- 打法 ----------
def strat_pack(ctx, T, Rv, F=None):
    F = ctx.F if F is None else F
    pos = pd.DataFrame({"trend": strategy_position(F[f"ret{T}"], "trend"),
                        "rev": strategy_position(F[f"ret{Rv}"], "rev")})
    pos["half"] = 0.5 * (pos["trend"] + pos["rev"])
    pos["bh"] = 1.0
    bt = {c: backtest(pos[c], ctx.bars, ctx.f, 1.0) for c in pos}
    net1 = pd.DataFrame({c: bt[c]["net"] for c in pos})
    net2 = pd.DataFrame({c: bt[c]["net"] + bt[c]["cost"] for c in pos})      # 成本加倍
    gross = pd.DataFrame({c: bt[c]["gross"] for c in pos})
    return {"pos": pos, "net": {1: net1, 2: net2}, "gross": gross}


def build_table(ctx, states, net, period="dev"):
    m = ctx.P[period].mask(ctx.idx) & net["trend"].notna().values
    tab, det = {}, {}
    k = int(states.max()) + 1 if (states >= 0).any() else 0
    for s in range(k):
        sel = m & (states.values == s)
        h = int(sel.sum())
        mt = float(net["trend"].values[sel].mean()) if h else 0.0
        mr = float(net["rev"].values[sel].mean()) if h else 0.0
        if h < ctx.cfg["rulers"]["table_min_hours"]:
            ch, why = "flat", "樣本不足 500 小時"
        elif max(mt, mr) <= 0:
            ch, why = "flat", "兩個打法平均都不是正的"
        else:
            ch, why = ("trend" if mt >= mr else "rev"), "取平均較高者"
        tab[str(s)] = ch
        det[str(s)] = {"hours": h, "mean_trend": mt, "mean_rev": mr, "choice": ch, "why": why}
    return tab, det


def switch_bt(ctx, states, table, pos, cost_mult=1.0):
    p = np.zeros(len(states))
    for s, ch in table.items():
        if ch in ("trend", "rev"):
            sel = states.values == int(s)
            p[sel] = pos[ch].values[sel]
    return backtest(pd.Series(p, index=states.index), ctx.bars, ctx.f, cost_mult)


def pnl_frame(ctx, states, table, pack, cm):
    bt = switch_bt(ctx, states, table, pack["pos"], float(cm))
    df = pack["net"][cm].copy()
    df["switch"] = bt["net"]
    return df


# ---------- 尺 ----------
def period_sharpes(ctx, pnl, period):
    m = ctx.P[period].mask(ctx.idx)
    return {c: sharpe(pnl[c].values[m]) for c in pnl.columns}


def gate(ctx, pnl):
    sh = period_sharpes(ctx, pnl, "val")
    best = max(OPP, key=lambda c: sh[c])
    return {"sharpe_val": sh, "best_opponent_val": best, "pass": bool(sh["switch"] >= sh[best])}


def group_stats(ctx, states, net, period):
    """尺 A 的原料：各狀態「接下來 24 小時」的追趨勢 / 逆勢扣成本報酬與實現波動，及兩兩差異。"""
    H = ctx.cfg["rulers"]["fwd_hours"]
    m = ctx.P[period].mask(ctx.idx, horizon_hours=H)
    y = {"trend": net["trend"].rolling(H).sum().shift(-(H - 1)),
         "rev": net["rev"].rolling(H).sum().shift(-(H - 1)),
         "vol": np.sqrt((ctx.R ** 2).rolling(H).sum().shift(-(H - 1)))}
    return {k: group_mean_diffs(v[m], states[m], ctx.cfg["seed"]) for k, v in y.items()}


def ruler_a(ctx, test_stats, val_stats):
    mn = ctx.cfg["rulers"]["min_state_hours_test"]
    rows = []
    for metric in ("trend", "rev", "vol"):
        hours = test_stats[metric]["hours"]
        vd = {(p["i"], p["j"]): p["diff"] for p in val_stats[metric]["pairs"]}
        for p in test_stats[metric]["pairs"]:
            i, j = p["i"], p["j"]
            elig = hours[i] >= mn and hours[j] >= mn
            lo, hi = p["ci95"]
            sig = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
            v = vd.get((i, j))
            cons = bool(v is not None and v != 0 and np.sign(v) == np.sign(p["diff"]))
            rows.append({"metric": metric, "i": i, "j": j, "diff": p["diff"], "ci95": p["ci95"], "eligible": bool(elig),
                         "significant": sig, "val_diff": v, "consistent": cons,
                         "counts": bool(elig and sig and (cons or metric == "vol"))})
    ret = [r for r in rows if r["metric"] != "vol"]
    n_elig = sum(r["eligible"] for r in ret)
    ok = any(r["counts"] for r in ret)
    short = sorted(int(s) for s, h in test_stats["trend"]["hours"].items() if h < mn)
    return {"verdict": PASS if ok else (UNDET if n_elig == 0 else FAIL), "n_comparisons": int(n_elig),
            "n_significant": int(sum(r["eligible"] and r["significant"] for r in ret)),
            "n_significant_and_consistent": int(sum(r["counts"] for r in ret)),
            "vol_separates": bool(any(r["counts"] for r in rows if r["metric"] == "vol")),
            "states_under_min_hours": short, "pairs": rows,
            "state_means": {m: test_stats[m]["means"] for m in ("trend", "rev", "vol")},
            "state_hours": test_stats["trend"]["hours"]}


def ruler_b(ctx, pnl, gate_pass):
    if not gate_pass:
        return {"verdict": FAIL, "reason": "驗證期夏普值低於最佳對手，未進期末考", "entered_test": False}
    m = ctx.P["test"].mask(ctx.idx)
    x = pnl[m]
    sh = {c: sharpe(x[c].values) for c in x.columns}
    best = max(OPP, key=lambda c: sh[c])
    d = sharpe_diff(x, "switch", best, ctx.cfg["seed"])
    return {"verdict": verdict_better(d["diff"], d["ci95"]), "entered_test": True, "sharpe": sh["switch"],
            "best_opponent": best, "best_opponent_sharpe": sh[best], "diff": d["diff"], "ci95": d["ci95"],
            "n_weeks": d["n_weeks"], "stats": stats(x["switch"].values)}


def durations(ctx, states, period):
    s = states.values[ctx.P[period].mask(ctx.idx)]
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
    if not runs:
        return {"median": float("nan"), "mean": float("nan"), "n_runs": 0, "by_state_mean": {}}
    L = np.array([r[1] for r in runs])
    by = {}
    for st in sorted({r[0] for r in runs}):
        by[int(st)] = float(np.mean([r[1] for r in runs if r[0] == st]))
    return {"median": float(np.median(L)), "mean": float(L.mean()), "n_runs": int(len(L)), "by_state_mean": by}


def describe_states(ctx, states, periods):
    """每個狀態的白話描述用數字：平均波動、平均趨勢強度、資金費率水位、平均持續、佔比。"""
    m = np.zeros(len(ctx.idx), dtype=bool)
    for p in periods:
        m |= ctx.P[p].mask(ctx.idx)
    s = states.values
    tot = int((m & (s >= 0)).sum())
    runs = {}
    for p in periods:
        for st, v in durations(ctx, states, p)["by_state_mean"].items():
            runs.setdefault(st, []).append(v)
    out = {}
    for st in sorted(set(s[m & (s >= 0)])):
        sel = m & (s == st)
        F = ctx.F
        out[int(st)] = {"share": float(sel.sum() / tot), "hours": int(sel.sum()),
                        "vol_hourly_pct": float(100 * F["raw_vol24"].values[sel].mean()),
                        "trend_strength": float(F["raw_trend"].values[sel].mean()),
                        "abs_trend_strength": float(np.abs(F["raw_trend"].values[sel]).mean()),
                        "funding_pct_per_8h": float(100 * F["raw_fund"].values[sel].mean()),
                        "volume_heat": float(F["raw_volheat"].values[sel].mean()),
                        "mean_duration_hours": float(np.mean(runs.get(int(st), [np.nan])))}
    return out


# ---------- 打亂測試：整條流程重跑 ----------
def _shuffle_once(args):
    klines, funding, cfg, seed = args
    ks = shuffle_klines(klines, seed)
    ctx = Ctx(ks, funding, cfg)
    models = train_models(ctx, names=list(cfg["methods"]["main"]), workers=1)
    st = all_states(ctx, models)
    T, Rv = cfg["strategies"]["main"]["trend"], cfg["strategies"]["main"]["rev"]
    pack = strat_pack(ctx, T, Rv)
    mv = ctx.P["val"].mask(ctx.idx)
    mdv = mv | ctx.P["dev"].mask(ctx.idx)
    out = {"trend": sharpe(pack["gross"]["trend"].values[mdv]), "rev": sharpe(pack["gross"]["rev"].values[mdv])}
    for n in models:
        tab, _ = build_table(ctx, st[n], pack["net"][1])
        out[n] = sharpe(switch_bt(ctx, st[n], tab, pack["pos"])["gross"].values[mv])
    return out


def shuffle_runs(klines, funding, cfg, workers=4):
    jobs = [(klines, funding, cfg, cfg["seed"] + 1000 + i) for i in range(cfg["leakcheck"]["n_shuffles"])]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_shuffle_once, jobs))
