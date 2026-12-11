"""用法（在 composite_model/ 底下）：
  python -m experiments.rule_r5.run main      # 防偷看檢查 → 三條規則的成績與篩選 → 參考項目
本輪不讀期末考（2025-01-08 起）：本程式沒有解鎖指令；資料只讀到 2024-12-31。"""
from cm.experiment import single_thread
single_thread()

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.leakcheck import delay_test
from cm.ledger import Ledger
from cm.timeutil import fmt, to_ms
from experiments.rule_r5 import core as C

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"
_G = {}


def open_data(cfg):
    hold = to_ms(cfg["holdout_start"])
    end = to_ms(cfg["data_end"]) + 1
    assert end <= hold
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=end)
    D = C.Data(acc, cfg)
    for s, (k, m) in D.tabs.items():
        assert k["event_time_ms"].max() < end and (len(m) == 0 or m["event_time_ms"].max() < end), s
    assert D.close_ms[-1] < end and not acc.unlocked
    return acc, D


def _trunc_one(a):
    j, d = a
    D, P, daily, rt = _G["D"], _G["P"], _G["daily"], _G["rt"]
    cfg = D.cfg
    k, m = D.tabs[D.coins[j]]
    t = int(rt[d])
    p = C.coin_signal(C.as_of(k, t), C.as_of(m, t), cfg["features"], cfg["signal"]["read_hour_utc"], t)
    full = P[: d + 1, j]
    sig_ok = len(p) == d + 1 and (p[-1] == full[-1] or (np.isnan(p[-1]) and np.isnan(full[-1])))
    pos_ok = all(C.positions(p, r, cfg["rules"], cfg["signal"]["max_missing_days"])[-1] == daily[r][d, j] for r in C.RULES) if len(p) == d + 1 else False
    return j, d, bool(sig_ok), bool(pos_ok)


def truncation(D, base, n, seed):
    """截斷測試：抽 n 個（幣, 讀取日）。把該幣的輸入表砍到「該讀取時點已可得」，重算訊號、再從頭跑三條規則到那一天，必須與全量計算完全相同。
    訊號與部位各抽 n 個（不同的抽樣）。"""
    P, daily, rt = base["_P"], base["_daily"], base["_rt"]
    _G.update({"D": D, "P": P, "daily": daily, "rt": rt})
    rng = np.random.default_rng(seed)
    cand = np.argwhere(np.isfinite(P))                        # 讀得到訊號的（讀取日, 幣）
    out = {}
    for what in ("signal", "position"):
        pick = cand[rng.choice(len(cand), size=n, replace=False)]
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(_trunc_one, [(int(j), int(d)) for d, j in pick], chunksize=5))
        bad = [(j, d) for j, d, s, p in res if not (s if what == "signal" else p)]
        out[what] = {"n_tested": len(res), "n_mismatch": len(bad), "n_coins": len({j for j, *_ in res}), "pass": not bad,
                     "examples": [{"coin": D.coins[j], "t": fmt(int(rt[d]))} for j, d in bad[:5]]}
    out["pass"] = out["signal"]["pass"] and out["position"]["pass"]
    return out


def shuffle_runs(D, n, seed):
    rows = []
    for i in range(n):
        o = C.evaluate(D, R=C.shuffled_R(D, seed + 500 + i), seed_off=1000 + i, detail=False)
        rows.append({"selected": o["selected"], "selected_available_only": o["selected_available_only"]})
    return {"runs": rows, "n_runs": n, "runs_with_any_selected": int(sum(bool(r["selected"]) for r in rows)),
            "runs_with_any_selected_available_only": int(sum(bool(r["selected_available_only"]) for r in rows))}


def brief(o):
    """參考版本只存重點：各段夏普、乙 + 丙成本加倍、篩選結果。"""
    out = {"hour": o["hour"], "hi": o["hi"], "lo": o["lo"], "selected": o["selected"], "selected_available_only": o["selected_available_only"], "rules": {}}
    for r in C.RULES:
        d = o["rules"][r]
        out["rules"][r] = {ob: {p: {"sharpe": d["perf"][ob][p]["sharpe"], "sharpe_cost_x2": d["perf"][ob][p]["sharpe_cost_x2"]} for p in ("A", "B", "C", "BC")} for ob in C.OBJ}
        out["rules"][r]["trades_per_year"] = {ob: d["activity"][ob]["trades_per_year"] for ob in C.OBJ}
    out["hold"] = {ob: {p: {"sharpe": o["hold"][ob][p]["sharpe"], "sharpe_cost_x2": o["hold"][ob][p]["sharpe_cost_x2"]} for p in ("A", "B", "C", "BC")} for ob in C.OBJ}
    return out


def main(stage="main"):
    cfg = load_config(CFG)
    acc, D = open_data(cfg)
    run = Run(CFG, OUT / stage)
    run.log(f"資料到 {fmt(D.close_ms[-1])}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）")
    lc = cfg["leakcheck"]
    base = C.evaluate(D)
    leak = {"truncation": truncation(D, base, lc["n_truncation_points"], cfg["seed"])}
    run.log(f"截斷測試：訊號不一致 {leak['truncation']['signal']['n_mismatch']}、部位不一致 {leak['truncation']['position']['n_mismatch']}")
    if not leak["truncation"]["pass"]:
        run.save_json("防偷看檢查.json", leak)
        sys.exit("截斷測試未通過：停下來回報，不輸出任何結果。")
    leak["shuffle"] = shuffle_runs(D, lc["n_shuffles"], cfg["seed"])
    # 延遲測試：訊號多延後 24 小時（用前一天的讀數）。三條都算並記錄；依 v1.1 只有未延後績效為正者才判定。
    dl = C.evaluate(D, delay=lc["delay_days"], with_random=False)
    m = D.pmask("A") | D.pmask("B") | D.pmask("C")
    leak["delay"] = {}
    for r in C.RULES:
        leak["delay"][r] = {}
        for ob in C.OBJ:
            s0 = pd.Series(base["_pnl"][r][ob][m], index=D.idx[m])
            s1 = pd.Series(dl["_pnl"][r][ob][m], index=D.idx[m])
            leak["delay"][r][ob] = delay_test(s0, s1, cfg["seed"] + 9)
    run.save_json("防偷看檢查.json", leak)
    ref = {"read_hours": [brief(C.evaluate(D, hour=h, seed_off=10 + h)) for h in cfg["reference"]["read_hours"]],
           "thresholds": [brief(C.evaluate(D, hi=hi, lo=lo, seed_off=40 + i)) for i, (hi, lo) in enumerate(cfg["reference"]["thresholds"])]}
    led = Ledger(HERE / "試驗次數帳本.json")
    for r in C.RULES:
        led.record(f"{r}|04:00|80/20", "main", "主要：三條候選規則之一")
        for h in cfg["reference"]["read_hours"]:
            led.record(f"{r}|{h:02d}:00|80/20", "reference", "參考：換讀訊號時點")
        for hi, lo in cfg["reference"]["thresholds"]:
            if r != "R3":
                led.record(f"{r}|04:00|{int(hi*100)}/{int(lo*100)}", "reference", "參考：換門檻")
    P = base["_P"]
    avail = {s: {"first_signal": fmt(int(base["_rt"][np.flatnonzero(np.isfinite(P[:, j]))[0]])) if np.isfinite(P[:, j]).any() else None,
                 "last_bar": fmt(int(D.close_ms[np.flatnonzero(D.has_bar[:, j]).max()]))} for j, s in enumerate(D.coins)}
    res = {"stage": stage, "coins": D.coins, "main": C.strip(base), "reference": ref, "leakcheck": leak, "availability": avail, "ledger": led.count(),
           "holdout_reads": acc.reads_so_far(), "data_end": fmt(D.close_ms[-1]), "versions": versions()}
    run.save_json("結果.json", res)
    print("完成；入選（主要讀法）", base["selected"], "凍結", base["frozen"], "；只看有資料的格子", base["selected_available_only"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
