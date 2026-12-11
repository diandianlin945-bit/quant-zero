"""用法（在 composite_model/ 底下）：
  python -m experiments.holdout_r1.run rehearsal                              # 彩排（2024 年，不解鎖）
  python -m experiments.holdout_r1.run final "UNLOCK-HOLDOUT holdout-r1"      # 期末考：只能執行一次
"""
from cm.experiment import single_thread
single_thread()

import copy
import sys
from pathlib import Path

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.store import log_event
from cm.timeutil import fmt, to_ms
from experiments.holdout_r1 import core as C
from experiments.rule_r5 import core as R5

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
FROZEN_CFG = HERE.parent / "rule_r5" / "config.yaml"
ITEMS = ["項目一：BTC 上 L 百分位最高組 − 最低組的接下來 24 小時報酬（單尾檢定）", "項目二：R1 對一直持有 1 倍多單（BTC；扣成本、成本加倍）",
         "參考 1：項目一在固定名單 10 個幣上的平均差距與逐幣方向", "參考 2：R1 在 10 幣組合上對一直持有（扣成本、成本加倍）",
         "參考 3：R1 與一直持有的年化報酬、最大回落、在場時間比例、交易次數（BTC 與 10 幣組合）", "參考 4：分年的項目一差距與 R1 對一直持有的夏普值差",
         "參考 5：R1 相對隨機空手版本的百分位", "參考 6：接下來 72 小時報酬版本的項目一"]


def main(stage, confirm=None):
    cfg = load_config(CFG)
    st = cfg["stages"][stage]
    c5 = copy.deepcopy(load_config(FROZEN_CFG))                 # 凍結的規則與參數
    c5["periods"] = {"B": st["parts"]["p1"], "C": st["parts"]["p2"]}
    hold, end = to_ms(cfg["holdout_start"]), to_ms(st["data_end"]) + 1
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=end)
    run = Run(CFG, HERE / "output" / stage)
    if st["unlock"]:
        n = acc.unlock_holdout(confirm)
        run.log(f"期末考解鎖：第 {n} 次讀取")
    else:
        assert end <= hold and confirm is None
    D = R5.Data(acc, c5)
    run.log(f"資料到 {fmt(D.close_ms[-1])}；解鎖 = {acc.unlocked}")
    if not st["unlock"]:
        assert D.close_ms[-1] < hold
    info24 = C.info_test(D, st, cfg, 24, cfg["seed"])
    info72 = C.info_test(D, st, cfg, 72, cfg["seed"] + 10)
    rule = C.rule_eval(D, st, cfg, cfg["seed"])
    v = C.verdict(info24, rule, cfg["alpha"])
    res = {"stage": stage, "period": st["period"], "parts": st["parts"], "part_names": st["part_names"], "coins": D.coins, "verdict": v,
           "item1_ret24": info24, "ref_ret72": info72, "rule": rule, "items_computed": ITEMS, "holdout_reads": acc.reads_so_far(),
           "data_end": fmt(D.close_ms[-1]), "frozen_params": {"signal": c5["signal"], "rules": c5["rules"], "features": c5["features"]}, "versions": versions()}
    run.save_json("結果.json", res)
    if st["unlock"]:
        log_event("holdout_access", {"spec_id": cfg["spec_id"], "granted": False, "reason": "讀取完成，重新上鎖", "items_computed": ITEMS})
        run.log(f"讀取完成，重新上鎖；本規格累計讀取 {acc.reads_so_far()} 次；計算項目：{ITEMS}")
    print("完成", stage, v["verdict"] if st["unlock"] else "(彩排)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
