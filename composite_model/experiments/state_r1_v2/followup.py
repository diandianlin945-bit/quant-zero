"""研究線回覆（2026-12-10）後的補報。只用上鎖資料（事件時間 < 期末考起點），不解鎖期末考。
用法（在 composite_model/ 底下）：python -m experiments.state_r1_v2.followup

產出（output/followup_2026-12-10/）：
  1. 替代尺 A：驗證期各狀態「接下來 24 小時」追趨勢 / 逆勢報酬（扣成本、未扣成本），兩兩差異與 95% 區間。
     —— 描述性，不作為通過與否的裁定。
  2. 每個狀態的白話描述（開發期 + 驗證期），含平均短波動 → 判定 P1。
  3. 三張狀態上色圖，只畫到 2024-12-31。
  4. 開發期、驗證期七個對象的完整成績（扣成本 / 未扣成本）。
  5. 三種方法的對照表與開發期樣本時數。
  6. 敏感度（事後分析，不採用）：2024-10-28 20:00 那根成交量為 0 的 K 線視為缺資料。
凍結的模型與對照表原封不動沿用；不重訓、不改任何參數。"""
from cm.experiment import single_thread
single_thread()

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.costs import backtest
from cm.experiment import Run, load_config
from cm.ledger import Ledger
from cm.scoring import make_periods, sharpe, stats, sharpe_diff
from cm.timeutil import fmt, to_ms
from experiments.state_r1_v2 import pipeline as PL
from experiments.state_r1_v2 import report
from experiments.state_r1_v2.features import Z

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
DEV = HERE / "output" / "dev"
OUT = HERE / "output" / "followup_2026-12-10"
OBJ = ["opt1", "opt2", "opt3", "trend", "rev", "half", "bh"]
ZERO_BAR_OPEN = "2024-10-28 20:00"


def perf_row(bt, m):
    """一個對象在一段期間的成績。bt：cm.costs.backtest 的輸出；m：期間遮罩。"""
    x = bt[m]
    ok = x["net"].notna().values
    x = x[ok]
    yrs = len(x) / 8760.0
    turn = bt["pos"].diff().abs().fillna(bt["pos"].abs())[m][ok]
    g, f, c, n = (x[k].values for k in ("gross", "funding", "cost", "net"))
    sn, sg = stats(n), stats(g)
    return {"hours": int(len(x)),
            "sharpe_net": sn["sharpe"], "sharpe_gross": sg["sharpe"], "sharpe_net_cost_x2": sharpe(n + c),
            "ann_return_net": sn["ann_return"], "ann_return_gross": sg["ann_return"],
            "total_return_net": sn["total_return"], "total_return_gross": sg["total_return"],
            "max_drawdown_net": sn["max_drawdown"], "max_drawdown_gross": sg["max_drawdown"],
            "n_position_changes": int((turn > 0).sum()), "turnover_x_capital": float(turn.sum()),
            "position_changes_per_year": float((turn > 0).sum() / yrs),
            "fee_slip_per_year": float(-c.sum() / yrs), "funding_per_year": float(-f.sum() / yrs),
            "time_in_market": float((x["pos"].values != 0).mean())}


def bt_all(ctx, states, tables, T, Rv):
    """七個對象的逐小時損益表。"""
    pack = PL.strat_pack(ctx, T, Rv)
    out = {c: backtest(pack["pos"][c], ctx.bars, ctx.f, 1.0).reindex(ctx.F.index) for c in PL.OPP}
    for n, tab in tables.items():
        out[n] = PL.switch_bt(ctx, states[n], tab, pack["pos"], 1.0).reindex(ctx.F.index)
    return out, pack


def ruler_a_desc(ctx, states, pack, name):
    """替代尺 A（驗證期）：扣成本與未扣成本各一組。"""
    out = {}
    for label, net in (("net", pack["net"][1]), ("gross", pack["gross"])):
        gs = PL.group_stats(ctx, states[name], net, "val")
        for metric in gs:
            for p in gs[metric]["pairs"]:
                lo, hi = p["ci95"]
                p["significant"] = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
        out[label] = gs
    return out


def gate_rows(ctx, states, tables, T, Rv):
    pack = PL.strat_pack(ctx, T, Rv)
    out = {}
    for n, tab in tables.items():
        out[n] = {str(cm): PL.gate(ctx, PL.pnl_frame(ctx, states[n], tab, pack, cm)) for cm in (1, 2)}
    return out


def main():
    cfg = load_config(CFG)
    P = make_periods(cfg["periods"])
    acc = DataAccess(cfg["spec_id"], P["test"].start_ms, repairs=False)   # 本輪在地基 v1.0 下定案：不套修補          # 上鎖；本程式從頭到尾不解鎖
    run = Run(CFG, OUT)
    k, f = acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"])
    assert k["event_time_ms"].max() < P["test"].start_ms and not acc.unlocked
    run.log(f"上鎖資料到 {fmt(k['event_time_ms'].max())}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）")
    ctx = PL.Ctx(k, f, cfg)
    main_m = list(cfg["methods"]["main"])
    T, Rv = cfg["strategies"]["main"]["trend"], cfg["strategies"]["main"]["rev"]
    models = {n: m for n, m in json.loads((DEV / "模型_凍結.json").read_text()).items() if n in main_m}
    fz = json.loads((DEV / "凍結_對照表_門檻_方向.json").read_text())
    tables = {n: fz[f"{n}|T{T}|R{Rv}"]["table"] for n in main_m}
    states = PL.all_states(ctx, models)

    # 重現檢查：狀態必須與開發期凍結時存下的一模一樣
    mdv = ctx.P["dev"].mask(ctx.idx) | ctx.P["val"].mask(ctx.idx)
    old = pd.read_csv(DEV / "狀態_開發與驗證期.csv", index_col=0)[main_m]
    same = bool((states[mdv][main_m].values == old.values).all())
    run.log(f"狀態與凍結版一致：{same}")
    assert same

    res = {"note": "描述性，不作為通過與否的裁定。期末考未解鎖。", "holdout_reads": acc.reads_so_far(),
           "data_end_locked": fmt(k["event_time_ms"].max()), "states_reproduced": same}

    # 1) 替代尺 A（驗證期）
    bts, pack = bt_all(ctx, states, tables, T, Rv)
    res["ruler_a_validation"] = {n: ruler_a_desc(ctx, states, pack, n) for n in main_m}
    # 與凍結時存下的驗證期數字核對（扣成本版應完全相同）
    chk = {}
    for n in main_m:
        a = res["ruler_a_validation"][n]["net"]
        b = fz[f"{n}|T{T}|R{Rv}"]["val_stats"]["1"]
        chk[n] = bool(all(abs(a[mt]["means"][s] - b[mt]["means"][str(s)]) < 1e-15 for mt in a for s in a[mt]["means"]))
    res["ruler_a_matches_frozen_val_stats"] = chk
    run.log(f"替代尺 A 扣成本版與凍結數字一致：{chk}")

    # 2) 狀態描述（開發期 + 驗證期）
    res["state_description_dev_val"] = {n: PL.describe_states(ctx, states[n], ["dev", "val"]) for n in main_m}
    res["duration"] = {p: {n: PL.durations(ctx, states[n], p) for n in main_m} for p in ("dev", "val")}

    # 3) 圖：只畫到 2024-12-31
    cut = states[states.index <= P["val"].end_ms + 5000]
    report.figures(ctx, cut, OUT, cfg)
    res["figure_end"] = fmt(int(cut.index.max()))

    # 4) 七個對象的成績（開發期、驗證期）
    #    只算五個特徵都可用的時點（開發期前 180 天是暖身，所有對象一律從同一個起點比）
    usable = ctx.F[Z].notna().all(axis=1).values
    pm = {p: ctx.P[p].mask(ctx.idx) & usable for p in ("dev", "val")}
    res["performance"] = {p: {o: perf_row(bts[o], pm[p]) for o in OBJ} for p in ("dev", "val")}
    res["performance_window"] = {p: [fmt(int(ctx.idx[pm[p]].min())), fmt(int(ctx.idx[pm[p]].max())), int(pm[p].sum())] for p in pm}
    #    切換打法 − 最佳對手 的夏普值差與 95% 區間（描述性）
    res["switch_vs_best_opponent"] = {}
    for p in ("dev", "val"):
        res["switch_vs_best_opponent"][p] = {}
        for kind in ("net", "gross"):
            df = pd.DataFrame({o: bts[o][kind].values[pm[p]] for o in OBJ}, index=ctx.idx[pm[p]])
            best = max(PL.OPP, key=lambda c: sharpe(df[c].values))
            res["switch_vs_best_opponent"][p][kind] = {n: {"best_opponent": best, **sharpe_diff(df, n, best, cfg["seed"])} for n in main_m}

    # 5) 對照表
    res["tables"] = {n: fz[f"{n}|T{T}|R{Rv}"]["table_detail"] for n in main_m}
    res["gate_as_is"] = gate_rows(ctx, states, tables, T, Rv)

    # 6) 敏感度（事後分析，不採用）：成交量為 0 的那根視為缺資料
    z = to_ms(ZERO_BAR_OPEN)
    bar = k[k["open_time_ms"] == z]
    assert len(bar) == 1 and float(bar["volume"].iloc[0]) == 0.0
    k2 = k.copy()                                  # 那一格保留時間，但價量全部設為空值（= 缺資料，不補）
    vcols = [c for c in k2.columns if not c.endswith("_ms")]
    k2[vcols] = k2[vcols].astype(float)
    k2.loc[k2["open_time_ms"] == z, vcols] = np.nan
    ctx2 = PL.Ctx(k2, f, cfg)
    assert (ctx2.idx == ctx.idx).all()
    st2 = PL.all_states(ctx2, models)
    tab2 = {}
    pack2 = PL.strat_pack(ctx2, T, Rv)
    for n in main_m:
        tab2[n], _ = PL.build_table(ctx2, st2[n], pack2["net"][1])
    bts2, _ = bt_all(ctx2, st2, tables, T, Rv)
    mv = ctx.P["val"].mask(ctx.idx)
    led = Ledger(HERE / "試驗次數帳本.json")
    for n in main_m:
        led.record(f"{n}|T{T}|R{Rv}|零量K線視為缺資料", "posthoc", "事後分析（研究線 2026-12-10 指示）；只報數字，不採用")
    res["sensitivity_zero_volume_bar_missing"] = {
        "label": "事後分析，不採用", "bar_open_utc": ZERO_BAR_OPEN,
        "tables_unchanged": {n: tab2[n] == tables[n] for n in main_m},
        "gate": gate_rows(ctx2, st2, tables, T, Rv),
        "performance_val": {o: perf_row(bts2[o], mv) for o in OBJ},
        "hours_unavailable_in_val": {n: {"as_is": int((states[n].values[mv] < 0).sum()),
                                         "missing": int((st2[n].values[mv] < 0).sum())} for n in main_m},
        "unavailable_window": [fmt(int(ctx.idx[mv][(st2["opt2"].values[mv] < 0)].min())),
                               fmt(int(ctx.idx[mv][(st2["opt2"].values[mv] < 0)].max()))],
        "states_identical_outside_window": {n: bool(((st2[n].values == states[n].values) | (st2[n].values < 0))[mdv].all())
                                            for n in main_m}}
    res["ledger"] = {"main": 3, "robust": 16, "posthoc": 3, "total": len(led.rows)}
    run.save_json("補報結果.json", res)
    print(json.dumps({"gate_as_is": {n: {c: round(v, 3) for c, v in g["1"]["sharpe_val"].items()} for n, g in res["gate_as_is"].items()},
                      "gate_missing": {n: {c: round(v, 3) for c, v in g["1"]["sharpe_val"].items()}
                                       for n, g in res["sensitivity_zero_volume_bar_missing"]["gate"].items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
