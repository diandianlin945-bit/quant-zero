"""讀期末考之前的核對（只輸出通過與否，不讀期末考）。 python -m experiments.holdout_r1.checks"""
from cm.experiment import single_thread
single_thread()

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cm.access import DataAccess
from cm.experiment import dir_fingerprint, load_config
from cm.timeutil import to_ms
from experiments.confirm_r4.core import pooled_test, wide_outcome
from experiments.holdout_r1 import core as C
from experiments.holdout_r1.run import CFG, FROZEN_CFG, HERE
from experiments.rule_r5 import core as R5
from experiments.sensor_r3.features import quintile

FREEZE_COMMIT = "cbe4ddc"
FROZEN = ["experiments/rule_r5/凍結文件.md", "experiments/rule_r5/core.py", "experiments/rule_r5/config.yaml", "experiments/confirm_r4/core.py",
          "experiments/sensor_r3/features.py", "experiments/state_r1_v2/features.py", "cm/costs.py", "cm/scoring.py", "cm/rolling.py", "cm/access.py", "cm/repair.py"]
rows = []


def ok(name, cond, note=""):
    rows.append((name, bool(cond), note))
    print("通過" if cond else "**未通過**", name, note)


def main():
    d = subprocess.run(["git", "diff", "--stat", FREEZE_COMMIT, "--"] + FROZEN, capture_output=True, text=True).stdout.strip()
    u = subprocess.run(["git", "status", "--short", "--"] + FROZEN, capture_output=True, text=True).stdout.strip()
    ok(f"凍結文件、規則程式、設定檔與地基程式自凍結（版本 {FREEZE_COMMIT}）後沒有任何更動", d == "" and u == "", f"比對 {len(FROZEN)} 個檔案")
    cfg = load_config(CFG)
    st = cfg["stages"]["rehearsal"]
    subprocess.run([sys.executable, "-m", "experiments.holdout_r1.run", "rehearsal"], check=True, capture_output=True)
    f1 = dir_fingerprint(HERE / "output" / "rehearsal")
    subprocess.run([sys.executable, "-m", "experiments.holdout_r1.run", "rehearsal"], check=True, capture_output=True)
    ok("彩排（2024 年）連跑兩次，輸出完全相同", f1 == dir_fingerprint(HERE / "output" / "rehearsal"))
    r = json.loads((HERE / "output" / "rehearsal" / "結果.json").read_text())
    r5 = json.loads((HERE.parent / "rule_r5" / "output" / "main" / "結果.json").read_text())["main"]
    same = True
    for o in ("BTC", "P10"):
        for k in ("sharpe", "sharpe_cost_x2", "ann_return", "max_drawdown"):
            same &= abs(r["rule"]["perf"]["R1"][o]["H"][k] - r5["rules"]["R1"]["perf"][o]["C"][k]) < 1e-12
            same &= abs(r["rule"]["perf"]["HOLD"][o]["H"][k] - r5["hold"][o]["C"][k]) < 1e-12
    ok("彩排算出的 2024 年 R1 與一直持有成績，與第 5 輪存檔的丙段數字完全相同（BTC 與 10 幣組合）", same)
    ok("彩排沒有讀期末考：資料終點在 2025-01-01 以前、讀取次數 0", r["holdout_reads"] == 0 and r["data_end"] <= "2025-01-01 00:00:00")
    # 單尾檢定：與第 4 輪的雙尾檢定用同一組抽樣時，雙尾 p 必須相同
    c5 = copy.deepcopy(load_config(FROZEN_CFG))
    c5["periods"] = {"B": st["parts"]["p1"], "C": st["parts"]["p2"]}
    acc = DataAccess(cfg["spec_id"], to_ms(cfg["holdout_start"]), data_end_ms=to_ms(st["data_end"]) + 1)
    D = R5.Data(acc, c5)
    per = C.period_of(st["period"])
    Y = wide_outcome(D.R, 24)
    its = []
    for j in range(len(D.coins)):
        sel = per.mask(D.idx, 25) & np.isfinite(Y[:, j])
        its.append((D.close_ms[sel], Y[sel, j], quintile(D.PL[:, j])[sel]))
    a, b = C.group_test(its[:1], per.start_ms, 2000, 5), pooled_test(its[:1], per.start_ms, 2000, 5)
    a2, b2 = C.group_test(its[1:], per.start_ms, 2000, 6), pooled_test(its[1:], per.start_ms, 2000, 6)
    ok("新寫的單尾檢定與第 4 輪檢定程式：差距與雙尾 p 完全相同（BTC 單幣、10 幣合併）",
       a["diff"] == b["diff"] and a["p_two_sided"] == b["p"] and a2["diff"] == b2["diff"] and a2["p_two_sided"] == b2["p"])
    # 單尾方向：人造資料，最高組後續報酬較低 → p 小；較高 → p 接近 1；無關 → 不小
    rng = np.random.default_rng(1)
    c, _, q = its[0]
    noise = rng.normal(0, 0.02, len(c))
    pn = C.group_test([(c, noise - 0.01 * (q == 4), q)], per.start_ms, 2000, 7)["p_one_sided"]
    pp = C.group_test([(c, noise + 0.01 * (q == 4), q)], per.start_ms, 2000, 7)["p_one_sided"]
    p0 = [C.group_test([(c, np.random.default_rng(100 + i).normal(0, 0.02, len(c)), q)], per.start_ms, 1000, 7)["p_one_sided"] for i in range(40)]
    ok("單尾方向正確（人造資料）：最高組較弱 → p 很小；最高組較強 → p 接近 1；無關的 40 組資料中 p < 0.05 的不超過 6 組",
       pn < 0.01 and pp > 0.99 and sum(x < 0.05 for x in p0) <= 6, f"無關資料中 p < 0.05 的有 {sum(x < 0.05 for x in p0)} 組（理論上約 2 組）")
    # 上鎖
    k = acc.klines("BTCUSDT")
    ok("未解鎖時讀不到 2025-01-01 以後的資料", k["event_time_ms"].max() <= to_ms("2025-01-01"))
    try:
        DataAccess(cfg["spec_id"] + "-示範", to_ms(cfg["holdout_start"])).unlock_holdout("隨便下的指令")
        refused = False
    except Exception:
        refused = True
    ok("指令不符時拒絕解鎖", refused)
    ok("本規格（holdout-r1）目前期末考讀取次數 0", acc.reads_so_far() == 0)
    md = ["# 讀期末考之前的核對", "", "| 項目 | 結果 | 備註 |", "|---|---|---|"] + [f"| {n} | {'通過' if c else '**未通過**'} | {t} |" for n, c, t in rows]
    (HERE / "程式核對.md").write_text("\n".join(md) + "\n")
    sys.exit(0 if all(c for _, c, _ in rows) else 1)


if __name__ == "__main__":
    main()
