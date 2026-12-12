"""用法（在 composite_model/ 底下）：
  python -m experiments.book_r6.run main      # 防偷看檢查 → 普查
本輪不讀期末考（2025-01-08 起）：本程式沒有解鎖指令；資料只讀到 2024-12-31。"""
from cm.experiment import single_thread
single_thread()

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.ledger import Ledger
from cm.timeutil import fmt, to_ms
from experiments.book_r6 import core as C

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"
_G = {}


def open_data(cfg):
    hold, end = to_ms(cfg["holdout_start"]), to_ms(cfg["data_end"]) + 1
    assert end <= hold
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=end)
    tb = C.load_tables(acc, cfg["symbol"])
    for k, v in tb.items():
        assert v["event_time_ms"].max() < end, k
    assert not acc.unlocked
    return acc, tb


def _trunc_one(t):
    tb, cfg, full = _G["tb"], _G["cfg"], _G["F"]
    part = C.build_features(C.as_of_tables(tb, t), cfg["features"])
    a = full.loc[t].values.astype(float)
    b = part.loc[t].values.astype(float) if t in part.index else np.full(len(a), np.nan)
    return int(t), [c for c, x, y in zip(full.columns, a, b) if not (x == y or (np.isnan(x) and np.isnan(y)))]


def truncation(ctx, n, seed):
    """截斷測試：抽 n 個「特徵 1 ～ 7 都有值」的時點，再抽 n 個「買賣價差有值」的時點；每張輸入表砍到該時點已可得，重算 8 個特徵，必須與全量計算完全相同。"""
    F = ctx.F
    rng = np.random.default_rng(seed)
    _G.update({"tb": ctx.tb, "cfg": ctx.cfg, "F": F})
    out = {}
    for name, cols in (("depth_features", [f"p_{c}" for c in C.DEPTH]), ("spread", ["p_spread"])):
        cand = F.index[F[cols].notna().all(axis=1)].values
        pick = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(_trunc_one, [int(t) for t in pick], chunksize=5))
        bad = [(t, c) for t, c in res if c]
        out[name] = {"n_tested": int(len(pick)), "n_mismatch": len(bad), "range": [fmt(pick[0]), fmt(pick[-1])] if len(pick) else None,
                     "examples": [{"t": fmt(t), "columns": c} for t, c in bad[:5]]}
    out["pass"] = all(v["n_mismatch"] == 0 for v in out.values())
    return out


def shuffle_runs(ctx, n, seed):
    rows = []
    for i in range(n):
        o = C.census(ctx, Y=C.shuffled_outcomes(ctx, seed + 500 + i), with_vol=False)
        ps = [r["p"] for r in o["main"] if r["adjudicated"]]
        rows.append({"n_bh_significant": o["summary"]["n_bh_significant"], "n_pass": o["summary"]["n_pass"], "n_watch": o["summary"]["n_watch"],
                     "min_p": float(min(ps)), "n_raw_p_below_0.05": int(sum(p < 0.05 for p in ps)), "family_size": o["summary"]["family_size"]})
    any_sig = sum(r["n_bh_significant"] > 0 for r in rows)
    lim = 7                                                  # 沿用第 3、4 輪：20 次裡 ≥ 7 次才算異常
    return {"runs": rows, "n_runs": n, "runs_with_any_bh_significant": int(any_sig), "runs_with_any_pass": int(sum(r["n_pass"] > 0 for r in rows)),
            "total_raw_p_below_0.05": int(sum(r["n_raw_p_below_0.05"] for r in rows)), "total_tests": int(sum(r["family_size"] for r in rows)),
            "flag_if_runs_with_any_at_least": lim, "pass": bool(any_sig < lim)}


def main(stage="main"):
    cfg = load_config(CFG)
    acc, tb = open_data(cfg)
    run = Run(CFG, OUT / stage)
    run.log(f"資料到 {fmt(tb['k']['event_time_ms'].max())}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）")
    ctx = C.Ctx(tb, cfg)
    lc = cfg["leakcheck"]
    leak = {"truncation": truncation(ctx, lc["n_truncation_points"], cfg["seed"])}
    run.log(f"截斷測試：{leak['truncation']}")
    if not leak["truncation"]["pass"]:
        run.save_json("防偷看檢查.json", leak)
        sys.exit("截斷測試未通過：停下來回報，不計算任何結果。")
    leak["shuffle"] = shuffle_runs(ctx, lc["n_shuffles"], cfg["seed"])
    run.save_json("防偷看檢查.json", leak)
    if not leak["shuffle"]["pass"]:
        sys.exit("打亂測試未通過：停下來回報，不計算任何結果。")
    out = C.census(ctx)
    from experiments.sensor_r3 import census as CS3
    from experiments.sensor_r3.features import FEATURES as F3N, build_features as bf3
    cfg3 = load_config(HERE.parent / "sensor_r3" / "config.yaml")
    cr = C.corr(ctx, bf3(CS3.load_tables(acc, cfg["symbol"]), cfg3["features"]))
    tab = lambda d: {"rows": list(d.index), "cols": list(d.columns), "matrix": [[None if not np.isfinite(x) else float(x) for x in r] for r in d.values]}
    led = Ledger(HERE / "試驗次數帳本.json")
    for f in C.NAMES:
        for t in cfg["census"]["main_targets"]:
            led.record(f"{f}|{t}", "main" if f in C.DEPTH else "reference", "主要：作裁定" if f in C.DEPTH else "參考：買賣價差不作裁定")
        led.record(f"{f}|vol24", "reference", "參考：接下來 24 小時實現波動")
    res = {"stage": stage, "features": [{"key": k, "name": n} for k, n in C.FEATURES], "round3_features": [{"key": k, "name": n} for k, _, n in F3N],
           "census": out, "segments": ctx.segments, "corr": {k: tab(v) for k, v in cr.items()}, "leakcheck": leak, "ledger": led.count(),
           "holdout_reads": acc.reads_so_far(), "data_end": fmt(tb["k"]["event_time_ms"].max()), "versions": versions()}
    run.save_json("結果.json", res)
    print("完成；通過", out["summary"]["n_pass"], "、值得追蹤", out["summary"]["n_watch"], "（作裁定的檢定", out["summary"]["family_size"], "個）")


if __name__ == "__main__":
    main(*sys.argv[1:2])
