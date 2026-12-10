"""用法（在 composite_model/ 底下）：
  python -m experiments.sensor_r3.run main      # 防偷看檢查 → 普查（2022 ～ 2024，另報 2020-07 ～ 2021-12 當參考）
期末考（2025-01-08 起）全程上鎖，本程式沒有解鎖指令；資料只讀到 2024-12-31。"""
from cm.experiment import single_thread
single_thread()

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.ledger import Ledger
from cm.timeutil import fmt, to_ms
from experiments.sensor_r3 import census as CS
from experiments.sensor_r3.features import FEATURES, NAMES, NEW, build_features, raw_features

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"
_G = {}


def open_data(cfg):
    hold = to_ms(cfg["holdout_start"])
    end = to_ms(cfg["data_end"]) + 1                       # 含收盤時間剛好是 2025-01-01 00:00 的那根（2024 年最後一小時）
    assert end <= hold
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=end)
    tb = CS.load_tables(acc, cfg["symbol"])
    for k, v in tb.items():
        assert len(v) == 0 or v["event_time_ms"].max() < end, k
    assert not acc.unlocked
    return acc, tb


def _trunc_one(t):
    tb, cfg, full = _G["tb"], _G["cfg"], _G["F"]
    part = build_features(CS.as_of_tables(tb, t), cfg["features"])
    a = full.loc[t].values.astype(float)
    b = part.loc[t].values.astype(float) if t in part.index else np.full(len(a), np.nan)
    return int(t), [c for c, x, y in zip(full.columns, a, b) if not (x == y or (np.isnan(x) and np.isnan(y)))]


def truncation(ctx, n, seed):
    """截斷測試：隨機抽 n 個時點，把每一張輸入表都砍到「該時點已可得」再重算 20 個特徵，必須與全量計算完全相同。"""
    F = ctx.F
    newp = [f"p_{c}" for c in NEW]
    cand = F.index[F[newp].notna().all(axis=1)].values       # 13 個新特徵都有值的時點
    pick = np.sort(np.random.default_rng(seed).choice(cand, size=min(n, len(cand)), replace=False))
    _G.update({"tb": ctx.tb, "cfg": ctx.cfg, "F": F})
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_trunc_one, [int(t) for t in pick], chunksize=5))
    bad = [(t, cols) for t, cols in res if cols]
    per = {c: sum(1 for _, cols in bad if f"p_{c}" in cols or f"raw_{c}" in cols) for c in NAMES}
    return {"n_tested": int(len(pick)), "n_mismatch": len(bad), "pass": len(bad) == 0, "mismatch_by_feature": per,
            "range": [fmt(pick[0]), fmt(pick[-1])], "examples": [{"t": fmt(t), "columns": cols} for t, cols in bad[:5]]}


def shuffle_runs(ctx, n, seed):
    rows = []
    for i in range(n):
        Y = CS.shuffled_outcomes(ctx, seed + 500 + i)
        out, summ = CS.census(ctx, ["ret24"], Y=Y, with_shift=False, with_ref=False)
        ps = [r["p"] for r in out["ret24"] if r["adjudicated"]]
        rows.append({"n_bh_significant": summ["ret24"]["n_bh_significant"], "n_pass": summ["ret24"]["n_pass"], "n_watch": summ["ret24"]["n_watch"],
                     "min_p": float(min(ps)), "n_raw_p_below_0.05": int(sum(p < 0.05 for p in ps)), "family_size": summ["ret24"]["family_size"]})
    any_sig = sum(r["n_bh_significant"] > 0 for r in rows)
    lim = 7                                                 # 打亂後本來就有約一成的機率出現至少一個；20 次裡 ≥ 7 次才算異常
    return {"runs": rows, "n_runs": n, "runs_with_any_bh_significant": int(any_sig), "runs_with_any_pass": int(sum(r["n_pass"] > 0 for r in rows)),
            "total_pass": int(sum(r["n_pass"] for r in rows)), "total_raw_p_below_0.05": int(sum(r["n_raw_p_below_0.05"] for r in rows)),
            "total_tests": int(sum(r["family_size"] for r in rows)), "flag_if_runs_with_any_at_least": lim, "pass": bool(any_sig < lim)}


def main(stage="main"):
    cfg = load_config(CFG)
    acc, tb = open_data(cfg)
    run = Run(CFG, OUT / stage)
    run.log(f"資料到 {fmt(tb['k']['event_time_ms'].max())}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）；修補過的 K 線 {int(tb['k']['repaired'].sum())} 根")
    ctx = CS.Ctx(tb, cfg)
    lc = cfg["leakcheck"]
    leak = {"truncation": truncation(ctx, lc["n_truncation_points"], cfg["seed"])}
    run.log(f"截斷測試：{leak['truncation']['n_mismatch']} 個不一致 / {leak['truncation']['n_tested']}")
    if not leak["truncation"]["pass"]:
        run.save_json("防偷看檢查.json", leak)
        sys.exit("截斷測試未通過：停下來回報，不計算任何結果。")
    leak["shuffle"] = shuffle_runs(ctx, lc["n_shuffles"], cfg["seed"])
    run.log(f"打亂測試：{lc['n_shuffles']} 次中，校正後出現至少一個顯著的有 {leak['shuffle']['runs_with_any_bh_significant']} 次；完整通過的特徵合計 {leak['shuffle']['total_pass']} 個")
    run.save_json("防偷看檢查.json", leak)
    if not leak["shuffle"]["pass"]:
        sys.exit("打亂測試未通過：停下來回報，不計算任何結果。")
    out, summ = CS.census(ctx)
    C = CS.corr_matrix(ctx)
    _, picks = raw_features(tb, cfg["features"])
    led = Ledger(HERE / "試驗次數帳本.json")
    for f in NAMES:
        led.record(f"{f}|ret24|2022-2024", "main", "主要：接下來 24 小時報酬")
        led.record(f"{f}|ret72|2022-2024", "reference", "參考：接下來 72 小時報酬")
        led.record(f"{f}|vol24|2022-2024", "reference", "參考：接下來 24 小時實現波動")
        for t in ("ret24", "ret72", "vol24"):
            led.record(f"{f}|{t}|2020-07～2021-12", "reference", "參考期")
    avail = {f: {"first": fmt(ctx.idx[np.isfinite(ctx.F[f'p_{f}'].values)][0] - 5000) if np.isfinite(ctx.F[f'p_{f}'].values).any() else None,
                 "raw_first": fmt(ctx.idx[np.isfinite(ctx.F[f'raw_{f}'].values)][0] - 5000) if np.isfinite(ctx.F[f'raw_{f}'].values).any() else None}
             for f in NAMES}
    res = {"stage": stage, "features": [{"key": k, "group": g, "name": nm, "new": k in NEW} for k, g, nm in FEATURES], "census": out, "summary": summ,
           "corr": {"names": NAMES, "matrix": [[None if not np.isfinite(x) else float(x) for x in row] for row in C.values]},
           "availability": avail, "breadth_picks": picks, "leakcheck": leak, "ledger": led.count(), "holdout_reads": acc.reads_so_far(),
           "data_end": fmt(tb["k"]["event_time_ms"].max()), "repaired_bars_in_data": int(tb["k"]["repaired"].sum()), "versions": versions()}
    run.save_json("結果.json", res)
    print("完成；通過", summ["ret24"]["n_pass"], "個、值得追蹤", summ["ret24"]["n_watch"], "個（作裁定的特徵", summ["ret24"]["family_size"], "個）")


if __name__ == "__main__":
    main(*sys.argv[1:2])
