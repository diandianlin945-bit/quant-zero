"""v2 新考卷：只看 2026-12-01 以後的日子，對舊考卷存活的設計（二、三）與 v1 原版做同一套判定。
用法：python tools/v2_new_exam.py <run_v2 的輸出資料夾>   → 寫出 <資料夾>/v2新考卷判定.json 並印出白話摘要"""
import sys, json, yaml
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from af import replay as rp
START = 20788   # 2026-12-01 的日序號（UTC）
ALIVE = ["設計二_慢速家族", "設計三_波動狀態"]   # 2022 舊考卷存活者（事前登記_v2選拔法.md、結果報告）
cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text())
od = Path(sys.argv[1]); out = {}
n, seed = cfg["replay"]["bootstrap_n"], cfg["replay"]["seed"]
for name in ["v1原版"] + ALIVE:
    out[name] = {}
    for L in cfg["selection"]["lookbacks_days"]:
        tab = pd.read_csv(od / name / f"L{L}" / f"每日_L{L}.csv", index_col="day")
        new = tab[tab.index >= START]
        if len(new) < 7:
            print(name, L, "新考卷天數不足", len(new)); continue
        j = rp.judge(new, n, seed)
        r = {"days": len(new), "judge": j}
        if name != "v1原版":
            v1 = pd.read_csv(od / "v1原版" / f"L{L}" / f"每日_L{L}.csv", index_col="day")
            d = new["pool_net"] - v1["pool_net"].reindex(new.index)
            m, ci = rp.boot_mean_ci(d, n, seed); r["比v1"] = {"mean_daily": m, "ci95": ci, "verdict": rp.verdict3(m, ci)}
        out[name][str(L)] = r
        a = j["A_放行組合（資金池模擬）"]
        print(f"{name} L{L} 新資料{len(new)}天 A年化 {a['mean_daily']*365:+.1%} 區間 [{a['ci95'][0]*365:+.0%}, {a['ci95'][1]*365:+.0%}] {a['verdict']}"
              f"｜累計 {j['pool_stats']['total_return']:+.2%}", flush=True)
(od / "v2新考卷判定.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
