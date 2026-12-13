"""月度選拔（規格第七節）、資金池（第十、十一節）、歷史重播與判定（第八節）。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from af.data import DAY_MS, BAR_MS, to_ms, fmt, month_starts
from af.candidates import build_targets
from af.runner import score_of, daily
from af.sim import Engine
from af import checks

PASS, FAIL, UNDET = "通過", "未通過", "無法判定"


# ---------------- 月度選拔 ----------------
def evaluate(df, day_s, L, chk, seed):
    """一個候選在回看窗 [s−L 天, s) 的各項數字與是否過門檻。"""
    w = df.loc[(df.index >= day_s - L) & (df.index < day_s)]
    r = {"days": int(len(w))}
    if len(w) < L:
        r.update(ok=False, why="回看窗資料不足")
        return r
    net = w.net.values
    half = L // 2
    r["sharpe"] = checks.sharpe_d(net)
    r["net2_sum"] = float(w.net2.sum())
    r["rebal"] = int(w.rebal.sum())
    r["h1"], r["h2"] = float(net[:half].sum()), float(net[half:].sum())
    dv = checks.delay_verdict(w.net, w.net_delayed, seed)
    r["delay"] = {k: dv[k] for k in ("sharpe_orig", "sharpe_delayed", "checked", "pass")}
    why = []
    if not r["sharpe"] > 1.0:
        why.append("夏普≤1")
    if not r["net2_sum"] > 0:
        why.append("成本加倍後不為正")
    if not r["rebal"] >= 60:
        why.append("再平衡<60次")
    if not (r["h1"] > 0 and r["h2"] > 0):
        why.append("前後半不是都為正")
    if not chk["truncation"]:
        why.append("截斷測試沒過")
    if not chk["shuffle"]:
        why.append("打亂測試沒過")
    if not dv["pass"]:
        why.append("延遲測試沒過")
    r["ok"] = not why
    r["why"] = "、".join(why)
    return r


def select(series, cands, day_s, L, chk, scfg, seed):
    ev = {c.cid: evaluate(series[c.cid], day_s, L, chk[c.cid], seed) for c in cands}
    passed = sorted([c for c in cands if ev[c.cid]["ok"]], key=lambda c: (-ev[c.cid]["sharpe"], c.cid))
    chosen, fam_n = [], {}
    for c in passed:
        if len(chosen) >= scfg["max_selected"]:
            break
        if fam_n.get(c.family, 0) >= scfg["max_per_family"]:
            ev[c.cid]["dropped"] = "同家族已滿 2 個"
            continue
        win = lambda x: series[x].net.loc[(series[x].index >= day_s - L) & (series[x].index < day_s)]
        rc = win(c.cid)
        bad = [o.cid for o in chosen if np.corrcoef(rc.values, win(o.cid).reindex(rc.index).values)[0, 1] > scfg["max_corr"]]
        if bad:
            ev[c.cid]["dropped"] = f"與已入選者相關 > {scfg['max_corr']}"
            continue
        chosen.append(c)
        fam_n[c.family] = fam_n.get(c.family, 0) + 1
    return chosen, ev


# ---------------- 資金池配重與衰退檢測 ----------------
def pool_weights(series, chosen, day_s, pcfg):
    """過去 30 天波動的倒數配重，單一上限 20%（超過的部分不再分給別人 —— 規格只寫上限）。"""
    if not chosen:
        return {}
    v = {}
    for c in chosen:
        x = series[c.cid].net.loc[(series[c.cid].index >= day_s - pcfg["vol_window_days"]) & (series[c.cid].index < day_s)]
        v[c.cid] = 1.0 / max(float(x.std()), 1e-6)
    tot = sum(v.values())
    w = {k: x / tot for k, x in v.items()}
    for _ in range(50):                      # 反覆封頂再把多出來的分給沒封頂的
        over = {k for k, x in w.items() if x > pcfg["max_weight"] + 1e-12}
        if not over:
            break
        free = [k for k in w if k not in over and w[k] < pcfg["max_weight"] - 1e-12]
        extra = sum(w[k] - pcfg["max_weight"] for k in over)
        for k in over:
            w[k] = pcfg["max_weight"]
        if not free:
            break
        ft = sum(w[k] for k in free)
        for k in free:
            w[k] += extra * w[k] / ft
    return w


def decay_bands(series, cid, day_s, L, pcfg, seed):
    x = series[cid].net.loc[(series[cid].index >= day_s - L) & (series[cid].index < day_s)].values
    rng = np.random.default_rng(seed)
    sums = x[rng.integers(0, len(x), size=(pcfg["decay_boot_n"], pcfg["decay_window_days"]))].sum(axis=1)
    return float(np.percentile(sums, pcfg["yellow_pct"])), float(np.percentile(sums, pcfg["red_pct"]))


# ---------------- 重播 ----------------
def replay(P, U, S, cands, series, chk, cfg, L, out_dir=None, capital=None, seed=None, selector=None):
    """selector=None 用 v1 選拔；給了就用它回傳的 (chosen, ev, 權重)（v2，見 af/selectors.py）。"""
    scfg, pcfg, rcfg = cfg["selection"], cfg["pool"], cfg["replay"]
    seed = rcfg["seed"] if seed is None else seed
    capital = capital or cfg["simulator"]["pool_capital"]
    fee = cfg["costs"]["fee"]
    data_end = to_ms(cfg["data"]["data_end"])
    months = month_starts(rcfg["first_selection"], rcfg["last_selection"])
    by_id = {c.cid: c for c in cands}
    log, months_out = [], []
    tgt_cache = {}

    def targets_of(c):
        if c.cid not in tgt_cache:
            tgt_cache[c.cid] = build_targets(P, c, score_of(P, c), U)
        return tgt_cache[c.cid]

    eng = Engine(capital, P.specs, fee, P.C)
    stream_rows, ctrl_rows, member_curves = [], [], []
    lights_log = []
    for mi, s in enumerate(months):
        e = months[mi + 1] if mi + 1 < len(months) else to_ms((pd.Timestamp(s, unit="ms") + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d"))  # 最後一個月：下個月 1 號（原本 +31 天，遇到 30 天的月份會誤判沒有資料；D-17）
        day_s, day_e = s // DAY_MS, e // DAY_MS
        if s - L * DAY_MS < to_ms("2022-01-01") or s > data_end:
            months_out.append({"month": fmt(s, "%Y-%m"), "status": "沒有資料（回看窗不足）"})
            continue
        if selector is None:
            chosen, ev = select(series, cands, day_s, L, chk, scfg, seed + mi)
            w = pool_weights(series, chosen, day_s, pcfg)
        else:
            chosen, ev, w = selector(series, cands, day_s, L, chk, scfg, seed + mi)
        bands = {c.cid: decay_bands(series, c.cid, day_s, L, pcfg, seed + mi) for c in chosen}
        has_next = e <= data_end
        rec = {"month": fmt(s, "%Y-%m"), "n_pass": int(sum(bool(v.get("ok")) for v in ev.values())),
               "selected": [{"cid": c.cid, "w": round(w[c.cid], 6), "sharpe_lb": round(ev[c.cid].get("sharpe", float("nan")), 3),
                             "yellow": bands[c.cid][0], "red": bands[c.cid][1]} for c in chosen],
               "fail_reasons": pd.Series([v.get("why", "") for v in ev.values() if not v.get("ok")], dtype=object).str.split("、").explode().value_counts().to_dict(),
               "status": "有樣本外結果" if has_next else "只有選拔、沒有下個月資料"}
        months_out.append(rec)
        if not has_next:
            continue
        # ---- 下一個月：資金池（同一個模擬器）＋ 燈號 ----
        k_lo = int(np.searchsorted(P.b, s - BAR_MS))       # 收盤在 s 的那一根 = 第一個決定列
        k_hi = int(np.searchsorted(P.b, e - BAR_MS))
        mult = {c.cid: 1.0 for c in chosen}
        yellow_since = {}
        TW = {c.cid: targets_of(c) for c in chosen}
        last_t = {c.cid: np.zeros(P.C) for c in chosen}
        nonsel = [c for c in cands if c.cid not in w and not c.family.startswith("X")]
        for d in range(day_s, day_e):
            # 燈號：用到前一天為止的單獨報酬（入池滿 14 天才檢查）
            if d - day_s >= pcfg["decay_window_days"]:
                for c in chosen:
                    if mult[c.cid] == 0.0:
                        continue
                    x = series[c.cid].net.loc[(series[c.cid].index >= d - pcfg["decay_window_days"]) & (series[c.cid].index < d)].sum()
                    y, rd = bands[c.cid]
                    new = mult[c.cid]
                    if x < rd:
                        new = 0.0
                    elif c.cid in yellow_since and d - yellow_since[c.cid] >= pcfg["decay_window_days"] and x < 0:
                        new = 0.0
                    elif x < y and mult[c.cid] == 1.0:
                        new = 0.5
                        yellow_since[c.cid] = d
                    if new != mult[c.cid]:
                        lights_log.append({"day": fmt(d * DAY_MS, "%Y-%m-%d"), "cid": c.cid, "from": mult[c.cid], "to": new, "r14": float(x)})
                        mult[c.cid] = new
            for k in range(max(k_lo, int(np.searchsorted(P.b, d * DAY_MS - BAR_MS))), min(k_hi, int(np.searchsorted(P.b, (d + 1) * DAY_MS - BAR_MS)))):
                any_dec = False
                for c in chosen:
                    W, rows = TW[c.cid]
                    if rows[k]:
                        last_t[c.cid] = W[k]
                        any_dec = True
                tw = None
                if any_dec or k == k_lo:
                    tw = np.zeros(P.C)
                    for c in chosen:
                        tw += w[c.cid] * mult[c.cid] * last_t[c.cid]
                eng.step(k + 1, P.f["open"][k + 1], P.f["fund"][k], tw, S[k])
            # 放行組（逐支單獨報酬加權）與對照組（未入選的全部等權）
            wsum = sum(w[c.cid] * mult[c.cid] for c in chosen)
            rel = sum(w[c.cid] * mult[c.cid] * series[c.cid].net.get(d, np.nan) for c in chosen) / wsum if wsum > 0 else 0.0
            rel2 = sum(w[c.cid] * mult[c.cid] * series[c.cid].net2.get(d, np.nan) for c in chosen) / wsum if wsum > 0 else 0.0
            cv = np.array([series[c.cid].net.get(d, np.nan) for c in nonsel])
            cv2 = np.array([series[c.cid].net2.get(d, np.nan) for c in nonsel])
            stream_rows.append((d, rel, rel2, len(chosen)))
            ctrl_rows.append((d, float(np.nanmean(cv)), float(np.nanmean(cv2))))
        for c in chosen:
            x = series[c.cid].net.loc[(series[c.cid].index >= day_s) & (series[c.cid].index < day_s + 30)]
            member_curves.append({"month": fmt(s, "%Y-%m"), "cid": c.cid, "cum": list(np.cumsum(x.values).round(8))})
    pool = daily(eng, P)
    stream = pd.DataFrame(stream_rows, columns=["day", "release", "release2", "n_sel"]).set_index("day")
    ctrl = pd.DataFrame(ctrl_rows, columns=["day", "control", "control2"]).set_index("day")
    oos_days = stream.index
    pool = pool.reindex(oos_days).fillna(0.0)
    res = {"lookback": L, "months": months_out, "lights": lights_log, "member_curves": member_curves,
           "fills": len(eng.fills), "rejected": len(eng.rejected)}
    daily_tab = pd.concat([pool[["gross", "funding", "fee", "slip", "net", "net2"]].add_prefix("pool_"), stream, ctrl], axis=1)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        daily_tab.to_csv(out / f"每日_L{L}.csv", float_format="%.10g")
        (out / f"月度選拔_L{L}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, sort_keys=True))
        pd.DataFrame(eng.fills, columns=["k", "coin", "dqty", "price", "fee", "slip"]).to_csv(out / f"成交_L{L}.csv.gz", index=False, float_format="%.10g",
                                                                                     compression={"method": "gzip", "mtime": 0})  # 壓縮檔不寫入時間戳，才能逐位比對
    return res, daily_tab, eng


# ---------------- 判定 ----------------
def boot_mean_ci(x: pd.Series, n, seed):
    import sys
    from cm.scoring import week_codes, boot_weights, _agg, ci95
    x = x.dropna()
    codes = week_codes(x.index.values * DAY_MS, int(x.index.values.min() * DAY_MS))
    W = boot_weights(codes.max() + 1, seed, n)
    m = (W @ _agg(codes, x.values)) / (W @ _agg(codes, np.ones(len(x))))
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), [float(lo), float(hi)]


def verdict3(mean, ci):
    """地基 cm/scoring.verdict_better 的三種結論：點估計 ≤ 0 → 未通過；> 0 且下界 > 0 → 通過；> 0 但下界 ≤ 0 → 無法判定。"""
    if not np.isfinite(mean) or mean <= 0:
        return FAIL
    return PASS if ci[0] > 0 else UNDET


def judge(daily_tab, n, seed):
    out = {}
    for name, col in (("A_放行組合（資金池模擬）", "pool_net"), ("A_成本加倍", "pool_net2")):
        m, ci = boot_mean_ci(daily_tab[col], n, seed)
        out[name] = {"mean_daily": m, "ci95": ci, "verdict": verdict3(m, ci)}
    for name, a, b in (("B_放行減對照", "release", "control"), ("B_成本加倍", "release2", "control2")):
        m, ci = boot_mean_ci(daily_tab[a] - daily_tab[b], n, seed)
        out[name] = {"mean_daily": m, "ci95": ci, "verdict": verdict3(m, ci)}
    A, B = out["A_放行組合（資金池模擬）"]["verdict"], out["B_放行減對照"]["verdict"]
    if A == PASS and B == PASS:
        overall = "通過（A、B 都過）→ 可進影子盤"
    elif A == PASS:
        overall = "只過 A（篩選沒有鑑別力）→ 回報研究線決定"
    elif A == UNDET:
        overall = "無法判定（A 的區間太寬）"
    else:
        overall = "未通過（A 沒過）"
    out["overall"] = overall
    x = daily_tab["pool_net"]
    eq = np.cumprod(1 + x.values)
    out["pool_stats"] = {"days": int(len(x)), "ann_return": float(x.mean() * 365), "ann_vol": float(x.std() * np.sqrt(365)),
                         "sharpe": checks.sharpe_d(x), "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
                         "total_return": float(eq[-1] - 1)}
    return out
