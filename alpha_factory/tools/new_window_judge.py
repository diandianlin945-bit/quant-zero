"""只看 2026-10-01 以後（新資料）的判定：同一套 judge、同樣重抽次數與種子。用法：python tools/new_window_judge.py 輸出資料夾..."""
import sys, json, yaml
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "composite_model"))
from af import replay as rp
START = 20727  # 2026-10-01 的日序號（UTC）
cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text())
for od in sys.argv[1:]:
    od = Path(od); res = {}
    for L in cfg["selection"]["lookbacks_days"]:
        tab = pd.read_csv(od / f"L{L}" / f"每日_L{L}.csv", index_col="day")
        new = tab[tab.index >= START]
        j = rp.judge(new, cfg["replay"]["bootstrap_n"], cfg["replay"]["seed"])
        sel = json.loads((od / f"L{L}" / f"月度選拔_L{L}.json").read_text())
        mons = {m["month"]: m for m in sel["months"]}
        curves = [m for m in sel["member_curves"] if m["month"] in ("2026-10", "2026-11")]
        wk1 = [c["cum"][min(6, len(c["cum"]) - 1)] / min(7, len(c["cum"])) for c in curves if c["cum"]]
        res[L] = {"days": len(new), "judge": j,
                  "selected": {k: [x if isinstance(x, str) else x.get("cid") for x in mons.get(k, {}).get("selected", [])] for k in ("2026-10", "2026-11")},
                  "status": {k: mons.get(k, {}).get("status") for k in ("2026-10", "2026-11")},
                  "first_week_mean_daily_bps": float(np.mean(wk1) * 1e4) if wk1 else None, "n_members": len(curves),
                  "monthly": ((1 + new[["pool_net", "release", "control"]]).groupby(pd.to_datetime(new.index * 86400000, unit="ms").strftime("%Y-%m")).prod() - 1).round(5).to_dict(orient="index")}
        a = j["A_放行組合（資金池模擬）"]; b = j["B_放行減對照"]
        print(od.name, L, j["overall"], "A年化", round(a["mean_daily"] * 365 * 100, 1), [round(x * 365 * 100, 1) for x in a["ci95"]],
              "B", b["verdict"], round(b["mean_daily"] * 365 * 100, 1), "第一週bps", res[L]["first_week_mean_daily_bps"], flush=True)
    (od / "新資料判定.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
