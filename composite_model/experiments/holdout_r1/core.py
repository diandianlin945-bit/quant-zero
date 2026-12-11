"""期末考：只算解鎖指令列出的項目。只有 R1 與「一直持有」，不計算其他任何規則、特徵或模型。
規則本身（positions）、訊號、損益一律呼叫第 5 輪凍結的程式（experiments/rule_r5/core.py），這裡不重寫。"""
import numpy as np
import pandas as pd

from cm.costs import FEE, SLIP
from cm.scoring import Period, sharpe, sharpe_diff, stats
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, to_ms
from experiments.confirm_r4.core import wide_outcome
from experiments.rule_r5 import core as R5
from experiments.sensor_r3.features import quintile

OBJ = R5.OBJ
PARTS = ["H", "p1", "p2"]


def period_of(v):
    return Period("x", to_ms(v[0]), to_ms(v[1]) + DAY_MS)


# ---------- 項目一：資訊檢定 ----------
def group_test(items, t0, n_boot, seed, hi=4, lo=0):
    """檢定量 = 各幣「L 百分位最高組 − 最低組」後續報酬差距的平均（只有一個幣時就是該幣的差距）。
    「L 與後續報酬無關」的假設下：組別留在原位，把結果以「週」為單位整塊重抽（放回）蓋上去；同一週所有幣一起抽（做法同第 3、4 輪）。
    單尾 p = 假設下抽到的差距 ≤ 實際差距的比例（越負越支持「散戶越偏多，之後越弱」）。另附雙尾 p 供對照。"""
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
        return {"diff": None, "p_one_sided": None, "p_two_sided": None, "per_item": [None] * len(items), "n_weeks": nW, "n_items": 0}
    T = float(np.nanmean(obs))
    with np.errstate(invalid="ignore"):
        Tb = np.nanmean(np.vstack(boots), axis=0)
    Tb = Tb[np.isfinite(Tb)]
    return {"diff": T, "p_one_sided": float((1 + (Tb <= T + 1e-15).sum()) / (len(Tb) + 1)),
            "p_two_sided": float((1 + (np.abs(Tb) >= abs(T) - 1e-15).sum()) / (len(Tb) + 1)), "null_sd": float(Tb.std()),
            "per_item": [None if not np.isfinite(x) else float(x) for x in obs], "n_weeks": nW, "n_items": int(np.isfinite(obs).sum())}


def info_test(D, st, cfg, H, seed):
    P = {"H": period_of(st["period"]), "p1": period_of(st["parts"]["p1"]), "p2": period_of(st["parts"]["p2"])}
    Y = wide_outcome(D.R, H)
    Q = np.column_stack([quintile(D.PL[:, j]) for j in range(len(D.coins))])
    def items(per, cols):
        out = []
        for j in cols:
            sel = per.mask(D.idx, H + 1) & np.isfinite(Y[:, j])
            out.append((D.close_ms[sel], Y[sel, j], Q[sel, j]))
        return out
    def groups(it):
        c, y, q = it
        return {"means": [float(y[q == k].mean()) if (q == k).any() else None for k in range(5)], "hours": [int((q == k).sum()) for k in range(5)],
                "hours_with_L": int((q >= 0).sum()), "hours_total": int(len(q))}
    t0 = P["H"].start_ms
    alts = list(range(1, len(D.coins)))
    btc = group_test(items(P["H"], [0]), t0, cfg["n_boot"], seed)
    btc.update(groups(items(P["H"], [0])[0]))
    ten = group_test(items(P["H"], alts), t0, cfg["n_boot"], seed + 1)
    ten["per_coin"] = dict(zip(D.coins[1:], ten.pop("per_item")))
    ten["coverage"] = {D.coins[j]: groups(it)["hours_with_L"] for j, it in zip(alts, items(P["H"], alts))}
    parts = {}
    for p in ("p1", "p2"):
        b = items(P[p], [0])[0]
        ok = (b[2] == 4).any() and (b[2] == 0).any()
        a = [float(y[q == 4].mean() - y[q == 0].mean()) for c, y, q in items(P[p], alts) if (q == 4).any() and (q == 0).any()]
        parts[p] = {"btc_diff": float(b[1][b[2] == 4].mean() - b[1][b[2] == 0].mean()) if ok else None, "btc_hours_top": int((b[2] == 4).sum()),
                    "btc_hours_bottom": int((b[2] == 0).sum()), "ten_coin_avg_diff": float(np.mean(a)) if a else None, "ten_coin_n": len(a)}
    return {"horizon_hours": H, "btc": btc, "ten_coins": ten, "parts": parts}


# ---------- 項目二：凍結規則 R1 對一直持有 ----------
def rule_eval(D, st, cfg, seed):
    c5 = D.cfg
    hour, rc, mm = c5["signal"]["read_hour_utc"], c5["rules"], c5["signal"]["max_missing_days"]
    P, di, rt = R5.signals(D, hour)
    act = R5.active_days(P)
    nC = P.shape[1]
    last_bar = np.array([np.flatnonzero(D.has_bar[:, j]).max() for j in range(nC)])
    alive = R5.hourly_pos(act.astype(float), di) * (np.arange(len(D.idx))[:, None] <= last_bar[None, :])
    daily = np.column_stack([R5.positions(P[:, j], "R1", rc, mm) for j in range(nC)])
    pos = {"R1": R5.hourly_pos(daily, di) * (alive > 0), "HOLD": alive}
    net = {k: {m: R5.pnl(D, v, m) for m in (1.0, 2.0)} for k, v in pos.items()}
    grs = {k: R5.pnl(D, v, gross=True) for k, v in pos.items()}
    per = {"H": st["period"], "p1": st["parts"]["p1"], "p2": st["parts"]["p2"]}
    hm = {p: (D.close_ms >= to_ms(v[0])) & (D.close_ms < to_ms(v[1]) + DAY_MS) for p, v in per.items()}
    dm = {p: (rt - KLINE_BUFFER_MS >= to_ms(v[0])) & (rt - KLINE_BUFFER_MS < to_ms(v[1]) + DAY_MS) for p, v in per.items()}
    out = {"perf": {}, "diff": {}, "activity": {}, "signal_days": {}}
    for name in ("R1", "HOLD"):
        out["perf"][name] = {}
        for o, j in OBJ.items():
            out["perf"][name][o] = {}
            for p, m in hm.items():
                c = stats(R5.combine(net[name][1.0], j)[m])
                c2 = stats(R5.combine(net[name][2.0], j)[m])
                c.update({"sharpe_cost_x2": c2["sharpe"], "ann_return_cost_x2": c2["ann_return"], "max_drawdown_cost_x2": c2["max_drawdown"],
                          "sharpe_gross": sharpe(R5.combine(grs[name], j)[m])})
                out["perf"][name][o][p] = c
    for o, j in OBJ.items():
        out["diff"][o] = {}
        for p, m in hm.items():
            d = {}
            for key, mult in (("cost_x1", 1.0), ("cost_x2", 2.0)):
                df = pd.DataFrame({"R1": R5.combine(net["R1"][mult], j)[m], "HOLD": R5.combine(net["HOLD"][mult], j)[m]}, index=D.idx[m])
                d[key] = sharpe_diff(df, "R1", "HOLD", seed + 5)
            out["diff"][o][p] = d
    # 在場時間、交易次數、平均持有天數（期間內；交易次數 = 部位有變動的天數，進出各算一次；10 幣組合取各幣平均，下市的幣不算）
    dz = daily * act
    chg = np.abs(np.diff(dz, axis=0, prepend=0.0)) > 1e-12
    alive_day = act & ((rt[:, None] - KLINE_BUFFER_MS) <= D.close_ms[last_bar][None, :])
    for p, m in dm.items():
        rows = []
        for j in range(nC):
            use = m & alive_day[:, j]
            if not use.any():
                rows.append(None)
                continue
            x = dz[use, j]
            on = x != 0
            starts = int((on & ~np.r_[False, on[:-1]]).sum())
            n = int(chg[use, j].sum())
            rows.append({"trades": n, "trades_per_year": float(n / (use.sum() / 365.0)), "time_in_market": float(on.mean()), "days": int(use.sum()),
                         "avg_hold_days": float(on.sum() / starts) if starts else None, "days_without_signal": int((~np.isfinite(P[use, j])).sum())})
        alt = [r for r in rows[1:] if r is not None]
        avg = lambda k: float(np.mean([r[k] for r in alt if r[k] is not None])) if any(r[k] is not None for r in alt) else None
        out["activity"][p] = {"BTC": rows[0], "P10": {k: avg(k) for k in ("trades", "trades_per_year", "time_in_market", "avg_hold_days", "days_without_signal")} | {"n_coins": len(alt)},
                              "per_coin": dict(zip(D.coins, rows))}
    # 隨機空手（算法同第 5 輪）：期間內把 R1 每天「做多 / 空手」的序列整段環狀平移隨機天數（所有幣同一個平移量），成本照算
    dsel = np.flatnonzero(dm["H"])
    N = len(dsel)
    rows = np.flatnonzero(hm["H"])
    dloc = di[rows] - dsel[0]
    shifts = np.random.default_rng(seed + 77).integers(1, N, size=cfg["random_n"])
    base = dz[dsel]
    prev = pos["R1"][rows[0] - 1]
    al = alive[rows] > 0
    Rr, Fr = D.R[rows], D.F[rows]
    sh = {o: [] for o in OBJ}
    for s in shifts:
        q = np.roll(base, -int(s), axis=0)
        ph = np.where(dloc[:, None] >= 0, q[np.clip(dloc, 0, None)], prev[None, :]) * al
        x = ph * Rr - ph * Fr - (FEE + SLIP) * np.abs(np.diff(ph, axis=0, prepend=prev[None, :]))
        for o, j in OBJ.items():
            sh[o].append(sharpe(R5.combine(x, j)))
    out["random_flat"] = {o: {"actual": out["perf"]["R1"][o]["H"]["sharpe"], "share_below_actual": float(np.mean(np.array(v) < out["perf"]["R1"][o]["H"]["sharpe"])),
                              "p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v), "days": int(N)}
                          for o, v in sh.items()}
    return out


def verdict(info24, rule, alpha):
    b = info24["btc"]
    one = bool(b["diff"] is not None and b["diff"] < 0 and b["p_one_sided"] < alpha)
    pf = rule["perf"]
    x1 = pf["R1"]["BTC"]["H"]["sharpe"] > pf["HOLD"]["BTC"]["H"]["sharpe"]
    x2 = pf["R1"]["BTC"]["H"]["sharpe_cost_x2"] > pf["HOLD"]["BTC"]["H"]["sharpe_cost_x2"]
    two = bool(x1 and x2)
    return {"item1": one, "item2": two, "item2_cost_x1": bool(x1), "item2_cost_x2": bool(x2),
            "verdict": "通過" if (one and two) else ("部分通過" if (one or two) else "未通過")}
