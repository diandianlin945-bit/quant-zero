"""第十八批：幣本位永續上線後做空（事前登記_第十八批_幣本位合約上線.md）"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
from run_batch14 import trade
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text()); cfg["data"]["load_start"] = "2020-01-01"
P = load(cfg)
U, _, _ = monthly_universe(P, month_starts("2020-01-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
tr = np.isfinite(P.f["close"]); small = U.sum(axis=1) < 5; U[small] = tr[small]
d1 = pd.read_parquet(ROOT / "data/d1.parquet"); pf = d1.groupby("sym").open_time.min()
si = {s: j for j, s in enumerate(P.syms)}
recs = []
for line in (ROOT / "data/coinm_perp_first.txt").read_text().split("\n"):
    p = line.split()
    if len(p) != 2:
        continue
    s = p[0] + "USDT"; t = to_ms(p[1])
    if s not in si or s not in pf or pf[s] > t - 30 * DAY_MS:
        continue
    k0 = int(np.searchsorted(P.b, t + DAY_MS))
    res = [trade(P, U, si[s], k0, H, -1) for H in (7, 14, 30)]
    if any(r is None for r in res):
        continue
    recs.append({"sym": s, "day": int(P.b[k0] // DAY_MS), **{f"H{H}": r[0] for H, r in zip((7, 14, 30), res)}, "平均": float(np.mean([r[0] for r in res]))})
df = pd.DataFrame(recs)
m, ci = boot_mean_ci(pd.Series(df["平均"].values, index=df["day"].values), 5000, 20261212)
out = {"事件數": len(df), "每筆平均淨報酬": m, "95%區間": ci, "結論": verdict3(m, ci), "中位": float(df["平均"].median()),
       "勝率": float((df["平均"] > 0).mean()), "各H平均": {c: float(df[c].mean()) for c in ("H7", "H14", "H30")}}
od = ROOT / "output/第十八批_幣本位上線"; od.mkdir(parents=True, exist_ok=True)
df.to_csv(od / "事件明細.csv", index=False); (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
