"""用法（在 composite_model/ 底下）：
  python -m experiments.state_r1_v2.run dev
  python -m experiments.state_r1_v2.run rehearsal
  python -m experiments.state_r1_v2.run final "UNLOCK-HOLDOUT state-r1-v2"     # 期末考，只能一次"""
from cm.experiment import single_thread
single_thread()

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.leakcheck import truncation_test, delay_test, shuffle_verdict
from cm.ledger import Ledger
from cm.scoring import make_periods, sharpe, stats, sharpe_diff, PASS, FAIL, UNDET
from cm.timeutil import fmt
from experiments.state_r1_v2 import pipeline as PL
from experiments.state_r1_v2.features import build_features, Z

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"


def feat_hash(F, m):
    return hashlib.sha256(np.ascontiguousarray(F.values[m]).tobytes()).hexdigest()


def compute_frozen(ctx, states, ledger=None):
    """讀期末考之前就要固定下來的東西：對照表、驗證期門檻、驗證期的方向。"""
    fz, packs = {}, {}
    for vid, m, T, Rv, role in PL.variants(ctx.cfg):
        if ledger is not None:
            ledger.record(vid, role, f"方法 {m}；追趨勢 {T} 小時；逆勢 {Rv} 小時")
        pack = packs.setdefault((T, Rv), PL.strat_pack(ctx, T, Rv))
        tab, det = PL.build_table(ctx, states[m], pack["net"][1])
        v = {"method": m, "trend_hours": T, "rev_hours": Rv, "role": role, "table": tab, "table_detail": det,
             "gate": {}, "val_stats": {}}
        for cm in (1, 2):
            v["gate"][str(cm)] = PL.gate(ctx, PL.pnl_frame(ctx, states[m], tab, pack, cm))
            v["val_stats"][str(cm)] = PL.group_stats(ctx, states[m], pack["net"][cm], "val")
        fz[vid] = v
    return fz


def final_eval(ctx, states, fz):
    res, packs = {"variants": {}, "opponents": {}}, {}
    for vid, v in fz.items():
        m, T, Rv = v["method"], v["trend_hours"], v["rev_hours"]
        pack = packs.setdefault((T, Rv), PL.strat_pack(ctx, T, Rv))
        r = {"method": m, "role": v["role"], "table": v["table"], "A": {}, "B": {}, "gate": v["gate"]}
        for cm in (1, 2):
            pnl = PL.pnl_frame(ctx, states[m], v["table"], pack, cm)
            ts = PL.group_stats(ctx, states[m], pack["net"][cm], "test")
            r["A"][str(cm)] = PL.ruler_a(ctx, ts, v["val_stats"][str(cm)])
            r["B"][str(cm)] = PL.ruler_b(ctx, pnl, v["gate"][str(cm)]["pass"])
            if cm == 1:
                r["_pnl"] = pnl
        r["duration_test"] = PL.durations(ctx, states[m], "test")
        r["duration_ok"] = bool(r["duration_test"]["median"] >= ctx.cfg["rulers"]["min_duration_median"])
        r["cost_x2_changes"] = {"A": r["A"]["1"]["verdict"] != r["A"]["2"]["verdict"],
                                "B": r["B"]["1"]["verdict"] != r["B"]["2"]["verdict"]}
        res["variants"][vid] = r
        key = f"T{T}|R{Rv}"
        if key not in res["opponents"]:
            mt = ctx.P["test"].mask(ctx.idx)
            res["opponents"][key] = {str(cm): {c: stats(pack["net"][cm][c].values[mt]) for c in PL.OPP} for cm in (1, 2)}
    # 機器學習有沒有加分（只看主要版本）
    main = {v["method"]: (vid, res["variants"][vid]) for vid, v in fz.items() if v["role"] == "main"}
    res["ml_bonus"] = {}
    b1 = main["opt1"][1]["B"]["1"]
    for m in ("opt2", "opt3"):
        bm = main[m][1]["B"]["1"]
        d = None
        if bm["entered_test"] and b1["entered_test"]:
            mt = ctx.P["test"].mask(ctx.idx)
            x = pd.DataFrame({"a": main[m][1]["_pnl"]["switch"].values[mt], "b": main["opt1"][1]["_pnl"]["switch"].values[mt]},
                             index=ctx.idx[mt])
            d = sharpe_diff(x, "a", "b", ctx.cfg["seed"])
        bonus = bm["verdict"] == PASS and (b1["verdict"] != PASS or (d is not None and d["ci95"][0] > 0))
        res["ml_bonus"][m] = {"bonus": bool(bonus), "vs_opt1_test": d}
    for r in res["variants"].values():
        r.pop("_pnl", None)
    return res


def leak_checks(ctx, acc, models, states, fz, run):
    cfg, lc = ctx.cfg, ctx.cfg["leakcheck"]
    main = list(cfg["methods"]["main"])
    out = {}
    # 1) 截斷測試：特徵
    ffn = lambda k, f: build_features(k, f, cfg["features"])
    usable = ctx.F[Z].notna().all(axis=1)
    t0 = int(ctx.F.index[usable.values][0])
    out["truncation_features"] = truncation_test(ffn, ctx.k, ctx.f, n=lc["n_truncation_points"], seed=cfg["seed"], t_min=t0)
    run.log(f"截斷測試（特徵）：{out['truncation_features']['n_mismatch']} 個不一致 / {out['truncation_features']['n_tested']}")
    # 1b) 截斷測試：狀態
    mm = {n: models[n] for n in main}
    sfn = lambda k, f: PL.all_states(ctx, mm, build_features(k, f, cfg["features"])).astype(float)
    out["truncation_states"] = truncation_test(sfn, ctx.k, ctx.f, n=lc["n_truncation_points_states"], seed=cfg["seed"] + 1, t_min=t0)
    run.log(f"截斷測試（狀態）：{out['truncation_states']['n_mismatch']} 個不一致 / {out['truncation_states']['n_tested']}")
    # 2) 延遲測試：所有特徵與訊號延後 1 小時
    T, Rv = cfg["strategies"]["main"]["trend"], cfg["strategies"]["main"]["rev"]
    Fd = ctx.F.shift(1)
    st_d = PL.all_states(ctx, mm, Fd)
    p0, p1 = PL.strat_pack(ctx, T, Rv), PL.strat_pack(ctx, T, Rv, Fd)
    mdv = ctx.P["dev"].mask(ctx.idx) | ctx.P["val"].mask(ctx.idx)
    out["delay"] = {}
    for c in ("trend", "rev"):
        out["delay"][c] = delay_test(p0["net"][1][c][mdv], p1["net"][1][c][mdv], cfg["seed"])
    for n in main:
        tab = fz[f"{n}|T{T}|R{Rv}"]["table"]
        a = PL.switch_bt(ctx, states[n], tab, p0["pos"])["net"][mdv]
        b = PL.switch_bt(ctx, st_d[n], tab, p1["pos"])["net"][mdv]
        out["delay"][n] = delay_test(a, b, cfg["seed"])
    run.log("延遲測試完成：" + str({k: v["pass"] for k, v in out["delay"].items()}))
    # 3) 打亂測試：整條流程重跑
    sh = PL.shuffle_runs(ctx.k, ctx.f, cfg)
    out["shuffle"] = {k: {**shuffle_verdict([s[k] for s in sh]), "sharpes": [s[k] for s in sh]} for k in sh[0]}
    run.log("打亂測試完成：" + str({k: v["pass"] for k, v in out["shuffle"].items()}))
    out["all_pass"] = bool(out["truncation_features"]["pass"] and out["truncation_states"]["pass"]
                           and all(v["pass"] for v in out["delay"].values()) and all(v["pass"] for v in out["shuffle"].values()))
    return out


def main(stage, confirm=None):
    cfg = load_config(CFG)
    P = make_periods(cfg["periods"])
    acc = DataAccess(cfg["spec_id"], P["test"].start_ms, repairs=False)   # 本輪在地基 v1.0 下定案：不套修補
    if stage == "dev":
        run = Run(CFG, OUT / "dev")
        ctx = PL.Ctx(acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"]), cfg)
        assert ctx.k["event_time_ms"].max() < P["test"].start_ms
        run.log(f"上鎖資料到 {fmt(ctx.k['event_time_ms'].max())}")
        models = PL.train_models(ctx)
        run.save_json("模型_凍結.json", models)
        states = PL.all_states(ctx, models)
        ledger = Ledger(HERE / "試驗次數帳本.json")
        fz = compute_frozen(ctx, states, ledger)
        run.save_json("凍結_對照表_門檻_方向.json", fz)
        mdv = ctx.P["dev"].mask(ctx.idx) | ctx.P["val"].mask(ctx.idx)
        states[mdv].to_csv(run.out / "狀態_開發與驗證期.csv")
        main_m = list(cfg["methods"]["main"])
        summ = {"data_end_locked": fmt(ctx.k["event_time_ms"].max()), "feature_hash_devval": feat_hash(ctx.F, mdv),
                "n_train": models["opt2"]["n_train"], "ledger": ledger.count(), "versions": versions(),
                "state_description_dev_val": {n: PL.describe_states(ctx, states[n], ["dev", "val"]) for n in main_m},
                "duration_val": {n: PL.durations(ctx, states[n], "val") for n in states.columns},
                "gate": {vid: {"pass": v["gate"]["1"]["pass"], "pass_cost_x2": v["gate"]["2"]["pass"],
                               "sharpe_val": v["gate"]["1"]["sharpe_val"], "table": v["table"]} for vid, v in fz.items()}}
        summ["leakcheck"] = leak_checks(ctx, acc, models, states, fz, run)
        run.save_json("開發期摘要.json", summ)
        for vid, g in summ["gate"].items():
            print(vid, "門檻", "過" if g["pass"] else "不過", {k: round(v, 2) for k, v in g["sharpe_val"].items()}, g["table"])
        lk = summ["leakcheck"]
        print("防偷看：截斷(特徵)", lk["truncation_features"]["pass"], "截斷(狀態)", lk["truncation_states"]["pass"],
              "延遲", {k: (v["pass"], round(v["sharpe_orig"], 2), round(v["sharpe_delayed"], 2)) for k, v in lk["delay"].items()},
              "打亂", {k: (v["pass"], round(v["mean_sharpe"], 2)) for k, v in lk["shuffle"].items()})
    elif stage == "rehearsal":
        run = Run(CFG, OUT / "rehearsal")
        c2 = copy.deepcopy(cfg)
        c2["periods"] = {"dev": ["2020-01-01", "2022-12-31"], "val": ["2023-01-08", "2023-12-31"], "test": ["2024-01-08", "2024-12-31"]}
        ctx = PL.Ctx(acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"]), c2)
        models = json.loads((OUT / "dev" / "模型_凍結.json").read_text())
        states = PL.all_states(ctx, models)
        res = final_eval(ctx, states, compute_frozen(ctx, states))
        run.save_json("彩排結果_不作結論.json", res)
        from experiments.state_r1_v2 import report
        report.figures(ctx, states, run.out, cfg)
        (run.out / "彩排_結果表.md").write_text(report.tables(res, cfg, {n: PL.describe_states(ctx, states[n], ["test"]) for n in cfg["methods"]["main"]}))
        print("彩排完成（只確認程式能跑完）")
    elif stage == "final":
        models = json.loads((OUT / "dev" / "模型_凍結.json").read_text())
        fz = json.loads((OUT / "dev" / "凍結_對照表_門檻_方向.json").read_text())
        dev_summ = json.loads((OUT / "dev" / "開發期摘要.json").read_text())
        if not dev_summ["leakcheck"]["all_pass"]:
            sys.exit("防偷看檢查未全數通過，不得讀期末考。")
        n = acc.unlock_holdout(confirm or "")
        run = Run(CFG, OUT / "final")
        run.log(f"期末考解鎖：本規格第 {n} 次讀取")
        ctx = PL.Ctx(acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"]), cfg)
        states = PL.all_states(ctx, models)
        mdv = ctx.P["dev"].mask(ctx.idx) | ctx.P["val"].mask(ctx.idx)
        old = pd.read_csv(OUT / "dev" / "狀態_開發與驗證期.csv", index_col=0)
        same_states = bool((states[mdv].values == old.values).all())
        same_feats = feat_hash(ctx.F, mdv) == dev_summ["feature_hash_devval"]
        run.log(f"開發與驗證期重現：狀態一致={same_states}；特徵一致={same_feats}")
        res = final_eval(ctx, states, fz)
        res["reproduced_dev_val"] = {"states": same_states, "features": same_feats}
        res["holdout_read_no"] = n
        res["data_end"] = fmt(ctx.k["event_time_ms"].max())
        main_m = list(cfg["methods"]["main"])
        res["state_description_test"] = {m: PL.describe_states(ctx, states[m], ["test"]) for m in main_m}
        res["state_description_all"] = {m: PL.describe_states(ctx, states[m], ["dev", "val", "test"]) for m in main_m}
        res["ledger"] = Ledger(HERE / "試驗次數帳本.json").count()
        run.save_json("期末考結果.json", res)
        states.to_csv(run.out / "狀態_全期間.csv")
        from experiments.state_r1_v2 import report
        report.figures(ctx, states, run.out, cfg)
        (run.out / "結果表.md").write_text(report.tables(res, cfg, res["state_description_test"]))
        print((run.out / "結果表.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
