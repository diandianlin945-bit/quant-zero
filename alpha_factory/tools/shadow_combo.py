"""影子盤組合帳（事前登記_影子盤組合帳.md）。讀 影子盤/每日損益.csv 與 影子盤/事件型/每日損益.csv，寫 影子盤/組合帳.csv 與 影子盤/組合帳摘要.json。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; SH = ROOT / "影子盤"
d = pd.read_csv(SH / "每日損益.csv").pivot(index="日期", columns="訊號", values="淨報酬")
ev = pd.read_csv(SH / "事件型" / "每日損益.csv").set_index("日期")["淨報酬"].rename("開新市場做空")
x = d.join(ev, how="inner").dropna()
press = x[["F07 搶買訊號", "M01 大單 L3", "M01 大單 L7"]].mean(axis=1)
out = pd.DataFrame({"主組合（F07 七成＋開新市場做空三成）": 0.7 * x["F07 搶買訊號"] + 0.3 * x["開新市場做空"],
                    "對照：等權（搶買類一半＋開新市場做空一半）": 0.5 * press + 0.5 * x["開新市場做空"],
                    "F07 單獨": x["F07 搶買訊號"], "開新市場做空 單獨": x["開新市場做空"]})
out.to_csv(SH / "組合帳.csv")
def stats(s):
    eq = (1 + s).cumprod(); return {"累積": float(eq.iloc[-1] - 1), "最大回撤": float((eq / eq.cummax() - 1).min()), "日波動": float(s.std())}
summ = {"資料到": str(out.index.max()), "天數": len(out), **{k: stats(v) for k, v in out.items()}}
(SH / "組合帳摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
print(json.dumps(summ, ensure_ascii=False, indent=1))
