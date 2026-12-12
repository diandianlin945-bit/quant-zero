"""alpha 工廠：歷史重播一鍵執行。
用法（在 alpha_factory/ 底下）：  python run_factory.py [輸出資料夾，預設 output/重播]
步驟：候選逐支模擬與三項檢查 → 三種回看窗各自月度選拔 + 資金池重播 → 判定 → 摘要。"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af.data import ROOT, manifest, DAY_MS, to_ms, fmt          # noqa: E402
from af import precompute, replay as rp, ledger                 # noqa: E402
from af.candidates import load_candidates                       # noqa: E402


def load_series(out_root, cands):
    d = Path(out_root) / "候選逐日"
    return {c.cid: pd.read_parquet(d / f"{c.cid.replace('|', '__')}.parquet") for c in cands}


def check_table(out_root, cands):
    js = json.loads((Path(out_root) / "檢查結果.json").read_text())
    tr = js["truncation"]
    return {c.cid: {"truncation": tr[f"{c.fn}|L{c.L_days}"]["pass"],
                    "shuffle": js["candidates"][c.cid]["shuffle"]["pass"]} for c in cands}, js


def fingerprint(path, exclude=("執行紀錄.log", "輸出指紋.json")):
    out = {}
    for f in sorted(Path(path).rglob("*")):
        if f.is_file() and f.name not in exclude:
            out[str(f.relative_to(path))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def survival_and_perf(res, series, cands):
    sel, perf, surv = [], {}, {}
    months = [m for m in res["months"] if m.get("status") == "有樣本外結果"]
    red = {}
    for x in res["lights"]:
        if x["to"] == 0.0:
            red.setdefault(x["cid"], []).append(x["day"])
    run = {}
    for m in months:
        s = to_ms(m["month"] + "-01")
        e = to_ms((pd.Timestamp(m["month"] + "-01") + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d"))
        ids = {x["cid"] for x in m["selected"]}
        for cid in ids:
            sel.append((m["month"], cid))
            sr = series[cid]
            perf[(m["month"], cid)] = float(sr.net.loc[(sr.index >= s // DAY_MS) & (sr.index < e // DAY_MS)].sum())
            reds = [d for d in red.get(cid, []) if m["month"] in d[:7]]
            days = ((to_ms(reds[0]) - s) // DAY_MS) if reds else (e - s) // DAY_MS
            run[cid] = run.get(cid, 0) + days
            if reds:
                surv.setdefault(cid, []).append(run.pop(cid))
        for cid in list(run):
            if cid not in ids:
                surv.setdefault(cid, []).append(run.pop(cid))
    for cid, d in run.items():
        surv.setdefault(cid, []).append(d)
    return sel, perf, surv


def main(out_root=None, procs=4, reuse=False):
    t0 = time.time()
    from af.candidates import config_path
    cfg = yaml.safe_load(config_path().read_text())
    out_root = Path(out_root or ROOT / "output/重播")
    out_root.mkdir(parents=True, exist_ok=True)
    logf = open(out_root / "執行紀錄.log", "a")
    log = lambda m: (logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}\n"), logf.flush(), print(m, flush=True))
    (out_root / "資料指紋.json").write_text(json.dumps(manifest(), indent=1, sort_keys=True))
    (out_root / "設定檔副本.yaml").write_text(config_path().read_text())
    (out_root / "家族設定副本.yaml").write_text((ROOT / "設定/families.yaml").read_text())
    cands, fams = load_candidates()
    lb = cfg["selection"]["lookbacks_days"]
    ledger.write_ledger(out_root, lb)
    if not (reuse and (out_root / "檢查結果.json").exists()):
        log("第一段：126 個候選逐支模擬 + 三項檢查")
        precompute.main(out_root, cfg, procs=procs)
    series = load_series(out_root, cands)
    chk, chkjs = check_table(out_root, cands)
    P, U, S, info = precompute.setup(cfg)
    summary = {"lookbacks": {}, "data_end": cfg["data"]["data_end"]}
    for L in lb:
        log(f"第二段：回看窗 {L} 天 —— 月度選拔 + 資金池重播")
        res, tab, eng = rp.replay(P, U, S, cands, series, chk, cfg, L, out_dir=out_root / f"L{L}")
        j = rp.judge(tab, cfg["replay"]["bootstrap_n"], cfg["replay"]["seed"])
        sel, perf, surv = survival_and_perf(res, series, cands)
        curves = [m["cum"] for m in res["member_curves"] if len(m["cum"]) >= 28]
        avg_curve = np.mean([c[:28] for c in curves], axis=0).tolist() if curves else []
        monthly = (1 + tab[["pool_net", "pool_net2", "release", "control"]]).groupby(
            pd.to_datetime(tab.index * DAY_MS, unit="ms").strftime("%Y-%m")).prod() - 1
        monthly.to_csv(out_root / f"L{L}" / "每月淨報酬.csv", float_format="%.8f")
        emap = ledger.exploration_map(cands, sel, perf, surv)
        pd.DataFrame(emap).to_csv(out_root / f"L{L}" / "探索地圖.csv", index=False)
        lb_mean = []
        for m in res["months"]:
            for x in m.get("selected", []):
                pass
        summary["lookbacks"][L] = {
            "judge": j, "n_months_oos": int(sum(1 for m in res["months"] if m.get("status") == "有樣本外結果")),
            "months_status": {m["month"]: m["status"] for m in res["months"]},
            "avg_selected": float(np.mean([len(m.get("selected", [])) for m in res["months"] if m.get("status") == "有樣本外結果"] or [0])),
            "months_zero_selected": int(sum(1 for m in res["months"] if m.get("status") == "有樣本外結果" and not m["selected"])),
            "n_selections": len(sel), "decay_curve_avg_cum_net_day1_28": avg_curve,
            "lights": {"yellow": sum(1 for x in res["lights"] if x["to"] == 0.5), "red": sum(1 for x in res["lights"] if x["to"] == 0.0)},
            "survival_days_mean": float(np.mean([d for v in surv.values() for d in v])) if surv else None,
            "pool_fills": res["fills"], "pool_rejected_orders": res["rejected"],
            "monthly": monthly.round(6).to_dict(orient="index"),
        }
        log(f"  L{L}：{j['overall']}；A 平均日報酬 {j['A_放行組合（資金池模擬）']['mean_daily']:.6f} 區間 {j['A_放行組合（資金池模擬）']['ci95']}；"
            f"B {j['B_放行減對照']['mean_daily']:.6f} 區間 {j['B_放行減對照']['ci95']}")
    # 三種回看窗的中位數（對實盤的預期）
    keys = ["ann_return", "sharpe", "max_drawdown"]
    summary["median_expectation"] = {k: float(np.median([summary["lookbacks"][L]["judge"]["pool_stats"][k] for L in lb])) for k in keys}
    summary["any_pass"] = any(summary["lookbacks"][L]["judge"]["overall"].startswith("通過") for L in lb)
    summary["checks"] = {"truncation_fail": [k for k, v in chkjs["truncation"].items() if not v["pass"]],
                         "shuffle_fail": [k for k, v in chkjs["candidates"].items() if not v["shuffle"]["pass"]]}
    (out_root / "摘要.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, sort_keys=True, default=float))
    fp = fingerprint(out_root)
    (out_root / "輸出指紋.json").write_text(json.dumps(fp, indent=1, sort_keys=True))
    log(f"完成，用時 {time.time() - t0:.0f} 秒")
    return summary


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0] if a else None, reuse="--reuse" in sys.argv)
