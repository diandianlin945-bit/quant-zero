"""第十七批：W01 用 2020-02～2021-06 再考（事前登記_第十七批_開新市場事件再考.md）"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
from run_batch14 import trade
from run_batch15 import events
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
cfg["data"]["load_start"] = "2020-01-01"
P = load(cfg)
U, _, _ = monthly_universe(P, month_starts("2020-01-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
trading = np.isfinite(P.f["close"])
small = U.sum(axis=1) < 5
U[small] = trading[small]
import run_batch15
ev = [e for e in events(P, ROOT / "data") if e[0] == "W01"]
# run_batch15.events 只收 2021-07 以後的合約；這裡依登記改收 2020-02～2021-06
d1 = pd.read_parquet(ROOT / "data/d1.parquet"); sp = pd.read_parquet(ROOT / "data/spot_d1.parquet")
pf = d1.groupby("sym").open_time.min(); sf = sp.groupby("sym").open_time.min()
qv1 = d1.sort_values("open_time").groupby("sym").quote_volume.first()
from run_batch14 import first_midnight_at_or_after
si = {s: j for j, s in enumerate(P.syms)}
ev = []
for s in pf.index:
    if s in sf and s in si and to_ms("2020-02-01") <= pf[s] < to_ms("2021-07-01") and sf[s] <= pf[s] - 30 * DAY_MS and qv1.get(s, 0) >= 2e7:
        j = si[s]; ok = np.where(trading[:, j])[0]
        ev.append((s, j, first_midnight_at_or_after(P, P.b[ok[0]] + DAY_MS)))
recs = []
for s, j, k0 in ev:
    res = [trade(P, U, j, k0, H, -1) for H in (7, 14, 30)]
    if any(r is None for r in res):
        continue
    recs.append({"sym": s, "day": int(P.b[k0] // DAY_MS), "籃子檔數": int(U[k0].sum()), **{f"H{H}": r[0] for H, r in zip((7, 14, 30), res)},
                 "平均": float(np.mean([r[0] for r in res]))})
df = pd.DataFrame(recs)
m, ci = boot_mean_ci(pd.Series(df["平均"].values, index=df["day"].values), 5000, 20261212)
out = {"事件數": len(df), "每筆平均淨報酬": m, "95%區間": ci, "結論": verdict3(m, ci), "中位": float(df["平均"].median()),
       "勝率": float((df["平均"] > 0).mean()), "各H平均": {c: float(df[c].mean()) for c in ("H7", "H14", "H30")}}
od = ROOT / "output/第十七批_W01_2020"; od.mkdir(parents=True, exist_ok=True)
df.to_csv(od / "事件明細.csv", index=False); (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(df.to_string()); print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
