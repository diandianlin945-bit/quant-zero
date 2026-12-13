"""v2 選拔法：v1 原版與三個設計在同一份候選逐日上比較。用法：AF_CONFIG=<設定檔> python run_v2.py 輸出資料夾 [--reuse]"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from af.candidates import load_candidates, config_path
from af import precompute, replay as rp, selectors as sl
from run_factory import load_series, check_table, fingerprint
from af.data import DAY_MS


def main(out_root, reuse=False):
    t0 = time.time()
    cfg = yaml.safe_load(config_path().read_text())
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "設定檔副本.yaml").write_text(config_path().read_text())
    (out_root / "選拔法副本.py").write_text((ROOT / "af/selectors.py").read_text())
    if not (reuse and (out_root / "檢查結果.json").exists()):
        precompute.main(out_root, cfg, procs=4)
    cands, _ = load_candidates()
    series = load_series(out_root, cands)
    chk, _ = check_table(out_root, cands)
    P, U, S, _ = precompute.setup(cfg)
    n, seed = cfg["replay"]["bootstrap_n"], cfg["replay"]["seed"]
    makers = {"v1原版": lambda: None, "設計一_剔除": sl.make_d1, "設計二_慢速家族": sl.make_d2, "設計三_波動狀態": lambda: sl.make_d3(P)}
    summ, tabs = {}, {}
    for name, mk in makers.items():
        summ[name] = {}
        for L in cfg["selection"]["lookbacks_days"]:
            res, tab, eng = rp.replay(P, U, S, cands, series, chk, cfg, L, out_dir=out_root / name / f"L{L}", selector=mk())
            tabs[(name, L)] = tab
            j = rp.judge(tab, n, seed)
            summ[name][str(L)] = {"judge": j, "months": {m["month"]: [len(m.get("selected", [])), m["status"]] for m in res["months"]},
                             "fills": res["fills"], "rejected": res["rejected"]}
            if name != "v1原版":
                d = tab["pool_net"] - tabs[("v1原版", L)]["pool_net"].reindex(tab.index)
                m, ci = rp.boot_mean_ci(d, n, seed)
                summ[name][str(L)]["比v1"] = {"mean_daily": m, "ci95": ci, "verdict": rp.verdict3(m, ci)}
            a = j["A_放行組合（資金池模擬）"]
            print(f"{name} L{L} 天數{len(tab)} A年化 {a['mean_daily']*365:+.3f} {[round(x*365,3) for x in a['ci95']]} {a['verdict']}"
                  f"｜B {j['B_放行減對照']['verdict']} {j['B_放行減對照']['mean_daily']*365:+.3f}"
                  + (f"｜比v1 {summ[name][str(L)]['比v1']['mean_daily']*365:+.3f}" if name != "v1原版" else ""), flush=True)
        summ[name]["中位年化A"] = float(np.median([summ[name][str(L)]["judge"]["A_放行組合（資金池模擬）"]["mean_daily"] * 365 for L in cfg["selection"]["lookbacks_days"]]))
        if name != "v1原版":
            summ[name]["中位年化比v1"] = float(np.median([summ[name][str(L)]["比v1"]["mean_daily"] * 365 for L in cfg["selection"]["lookbacks_days"]]))
    (out_root / "v2摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float, sort_keys=True))
    (out_root / "輸出指紋.json").write_text(json.dumps(fingerprint(out_root), indent=1, sort_keys=True))
    print("完成", int(time.time() - t0), "秒")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], reuse="--reuse" in sys.argv)
