"""用法（在 composite_model/ 底下）：
  python -m experiments.state_r2.run rehearsal     # 彩排：只用 2021 年底以前的資料，確認程式能跑、檢查會過，不作結論
  python -m experiments.state_r2.run main          # 正式：逐年前推 2022 ～ 2024
期末考（2025-01-08 起）全程上鎖，本程式沒有解鎖指令。"""
from cm.experiment import single_thread
single_thread()

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.leakcheck import delay_test, shuffle_klines, shuffle_verdict, truncation_test
from cm.ledger import Ledger
from cm.scoring import sharpe
from cm.timeutil import DAY_MS, HOUR_MS, fmt, to_ms
from experiments.state_r2 import pipeline as PL
from experiments.state_r2.features import build_features, zcols

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"


def rulers(ctx, S, with_random=True):
    methods = list(ctx.cfg["methods"])
    rc = ctx.cfg["ruler_c"]
    res = {"A": {m: {t: PL.ruler_a(ctx, S, m, t) for t in ("ret24", "vol24", "ret72")} for m in methods}}
    res["B"], bb = PL.ruler_b(ctx, S)
    res["C"], bc = {}, {}
    for H in [rc["trend_hours_main"]] + list(rc["trend_hours_robust"]):
        res["C"][str(H)], bc[H] = PL.ruler_c(ctx, S, H, with_random=with_random)
    res["describe"] = {m: PL.describe(ctx, S, m) for m in methods}
    return res, bb, bc


def _shuffle_once(args):
    k, f, cfg, seed, rounds_key = args
    ctx = PL.Ctx(shuffle_klines(k, seed), f, cfg, rounds_key)
    S = PL.all_states(ctx, [PL.train_round(ctx, ri, workers=1) for ri in range(len(ctx.rounds))])
    methods = list(cfg["methods"])
    out = {f"A_p:{m}": PL.ruler_a(ctx, S, m, "ret24")["p"] for m in methods}
    _, bb = PL.ruler_b(ctx, S)
    g = PL.pnl_df(ctx, bb, "gross")
    out["B:z1-z0"] = sharpe(g["z1"].values) - sharpe(g["z0"].values)
    for m in methods:
        out[f"B:{m}-z0"] = sharpe(g[m].values) - sharpe(g["z0"].values)
    _, bc = PL.ruler_c(ctx, S, cfg["ruler_c"]["trend_hours_main"], with_random=False)
    g = PL.pnl_df(ctx, bc, "gross")
    out["C:trend"] = sharpe(g["trend"].values)
    for m in methods:
        out[f"C:{m}"] = sharpe(g[m].values)
    return out


def leak_pre(ctx, models, run, rounds_key):
    """用到結果之前先做：截斷測試（特徵、狀態）與打亂測試（整條流程重跑）。"""
    cfg, lc = ctx.cfg, ctx.cfg["leakcheck"]
    out = {}
    ffn = lambda k, f: build_features(k, f, cfg["features"])
    t0 = int(ctx.idx[ctx.F[zcols("F2")].notna().all(axis=1).values][0])
    out["truncation_features"] = truncation_test(ffn, ctx.k, ctx.f, n=lc["n_truncation_points"], seed=cfg["seed"], t_min=t0)
    run.log(f"截斷測試（特徵，含兩個新特徵）：{out['truncation_features']['n_mismatch']} 個不一致 / {out['truncation_features']['n_tested']}")
    last = models[-1]
    sfn = lambda k, f: pd.DataFrame({n: PL.infer(m, build_features(k, f, cfg["features"]), cfg["min_run_hours"]) for n, m in last.items()},
                                    index=PL.hourly_grid_index(k)).astype(float)
    out["truncation_states"] = truncation_test(sfn, ctx.k, ctx.f, n=lc["n_truncation_points_states"], seed=cfg["seed"] + 1, t_min=t0)
    run.log(f"截斷測試（狀態，最後一個回合的五個模型）：{out['truncation_states']['n_mismatch']} 個不一致 / {out['truncation_states']['n_tested']}")
    jobs = [(ctx.k, ctx.f, cfg, cfg["seed"] + 1000 + i, rounds_key) for i in range(lc["n_shuffles"])]
    with ProcessPoolExecutor(4) as ex:
        sh = list(ex.map(_shuffle_once, jobs))
    out["shuffle"] = {}
    for key in sh[0]:
        v = [s[key] for s in sh]
        if key.startswith("A_p:"):
            out["shuffle"][key] = {"p_values": v}
        else:
            out["shuffle"][key] = {**shuffle_verdict(v), "values": v}
    ps = [p for k, v in out["shuffle"].items() if k.startswith("A_p:") for p in v["p_values"]]
    n_sig = int(sum(p < cfg["ruler_a"]["alpha"] for p in ps))
    limit = int(np.ceil(0.05 * len(ps) + 3 * np.sqrt(len(ps) * 0.05 * 0.95)))
    out["shuffle"]["A_summary"] = {"n_tests": len(ps), "n_p_below_alpha": n_sig, "flag_if_more_than": limit, "pass": n_sig <= limit}
    out["pre_pass"] = bool(out["truncation_features"]["pass"] and out["truncation_states"]["pass"]
                           and all(v["pass"] for k, v in out["shuffle"].items() if "pass" in v))
    run.log(f"打亂測試完成；事前檢查全過 = {out['pre_pass']}")
    return out


def leak_delay(ctx, models, bb, bc, run):
    """延遲測試（地基 v1.1 規則）：所有特徵與訊號延後 1 小時，整條流程重算。"""
    cfg = ctx.cfg
    Fd = ctx.F.shift(1)
    Sd = PL.all_states(ctx, models, Fd)
    _, bbd = PL.ruler_b(ctx, Sd, Fd)
    H = cfg["ruler_c"]["trend_hours_main"]
    _, bcd = PL.ruler_c(ctx, Sd, H, Fd, with_random=False)
    out = {}
    for tag, a, b in (("乙", bb, bbd), ("丙", bc[H], bcd)):
        p0, p1 = PL.pnl_df(ctx, a), PL.pnl_df(ctx, b)
        for c in p0.columns:
            if c in ("z0", "bh"):
                continue
            out[f"{tag}:{c}"] = delay_test(p0[c], p1[c], cfg["seed"])
    run.log("延遲測試完成：" + str({k: (v["checked"], v["pass"]) for k, v in out.items()}))
    return out


def main(stage):
    cfg = load_config(CFG)
    rehearsal = stage == "rehearsal"
    rounds_key = "rehearsal_rounds" if rehearsal else "rounds"
    if rehearsal:
        cfg["leakcheck"]["n_shuffles"] = 2
    hold = to_ms(cfg["holdout_start"])
    # 資料終點 = 最後一個測試日結束後 2 小時（只多讀 2 根 K 線，用來結算最後一個小時的損益）；之後的資料一律不讀
    data_end = to_ms(cfg[rounds_key][-1]["test"][1]) + DAY_MS + 2 * HOUR_MS
    assert data_end <= hold
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=data_end)     # 上鎖；套用修補層
    run = Run(CFG, OUT / stage)
    k, f = acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"])
    assert k["event_time_ms"].max() < hold and not acc.unlocked
    run.log(f"資料到 {fmt(k['event_time_ms'].max())}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）；修補過的 K 線 {int(k['repaired'].sum())} 根")
    ctx = PL.Ctx(k, f, cfg, rounds_key)
    run.log(f"訓練起點（特徵全部可用的第一天）：{fmt(ctx.start_ms)}")
    models = [PL.train_round(ctx, ri) for ri in range(len(ctx.rounds))]
    run.save_json("模型_各回合凍結.json", {r["name"]: m for r, m in zip(ctx.rounds, models)})
    leak = leak_pre(ctx, models, run, rounds_key)
    run.save_json("防偷看_事前檢查.json", leak)
    if not leak["pre_pass"]:
        sys.exit("截斷測試或打亂測試未通過：依規格停下來回報，不計算任何結果。")
    S = PL.all_states(ctx, models)
    res, bb, bc = rulers(ctx, S)
    leak["delay"] = leak_delay(ctx, models, bb, bc, run)
    leak["all_pass"] = bool(leak["pre_pass"] and all(v["pass"] for v in leak["delay"].values()))
    methods = list(cfg["methods"])
    if not rehearsal:
        led = Ledger(HERE / "試驗次數帳本.json")
        rc = cfg["ruler_c"]
        for m in methods:
            led.record(f"{m}|尺甲", "main", "資訊檢定：接下來 24 小時報酬")
            led.record(f"{m}|尺乙", "main", "用狀態調整部位大小")
            led.record(f"{m}|尺丙|T{rc['trend_hours_main']}", "main", "慢速趨勢進出場（主要版本）")
            for H in rc["trend_hours_robust"]:
                led.record(f"{m}|尺丙|T{H}", "robust", "慢速趨勢進出場（穩健性版本）")
        res["ledger"] = led.count()
    st = pd.DataFrame({m: np.where(ctx.round_of >= 0, np.choose(np.clip(ctx.round_of, 0, None), [S[ri][m] for ri in range(len(ctx.rounds))]), -1)
                       for m in methods}, index=ctx.idx)
    st["round"] = ctx.round_of
    st[ctx.round_of >= 0].to_csv(run.out / "狀態_測試期.csv")
    res.update({"stage": stage, "data_end": fmt(k["event_time_ms"].max()), "train_start": fmt(ctx.start_ms), "holdout_reads": acc.reads_so_far(),
                "repaired_bars_in_data": int(k["repaired"].sum()), "versions": versions(), "leakcheck": leak,
                "rounds": [{"name": r["name"], "label": r["label"], "train": [fmt(r["train"].start_ms), fmt(r["train"].end_ms)],
                            "test": [fmt(r["test"].start_ms), fmt(r["test"].end_ms)], "n_train": {m: models[i][m].get("n_train") for m in methods}}
                           for i, r in enumerate(ctx.rounds)]})
    run.save_json("結果.json", res)
    print("完成", stage, "；防偷看全過 =", leak["all_pass"])


if __name__ == "__main__":
    main(sys.argv[1])
