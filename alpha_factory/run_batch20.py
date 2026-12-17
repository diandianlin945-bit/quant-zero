"""第二十批：上架事件停損（事前登記_第二十批_上架事件停損.md）"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci
import run_batch14 as A, run_batch15 as B
from run_batch14 import trade, first_midnight_at_or_after
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text()); cfg["data"]["load_start"] = "2020-01-01"
P = load(cfg)
U, _, _ = monthly_universe(P, month_starts("2020-01-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
tr = np.isfinite(P.f["close"]); small = U.sum(axis=1) < 5; U[small] = tr[small]
BAD = {"1000SATSUSDT", "1000CATUSDT", "1000CHEEMSUSDT"}
ev = [("V02", j, k0) for f, j, k0, s in A.events(P, ROOT / "data") if f == "V02" and P.syms[j] not in BAD and P.b[min(k0, P.T - 1)] >= to_ms("2023-01-01")]
ev += [("W01", j, k0) for f, j, k0, s in B.events(P, ROOT / "data") if f == "W01"]
d1 = pd.read_parquet(ROOT / "data/d1.parquet"); sp = pd.read_parquet(ROOT / "data/spot_d1.parquet")
pf = d1.groupby("sym").open_time.min(); sf = sp.groupby("sym").open_time.min(); qv1 = d1.sort_values("open_time").groupby("sym").quote_volume.first()
si = {s: j for j, s in enumerate(P.syms)}
for s in pf.index:                                     # W01 2020-02～2021-06（第十七批）
    if s in sf and s in si and to_ms("2020-02-01") <= pf[s] < to_ms("2021-07-01") and sf[s] <= pf[s] - 30 * DAY_MS and qv1.get(s, 0) >= 2e7:
        j = si[s]; ok = np.where(tr[:, j])[0]; ev.append(("W01", j, first_midnight_at_or_after(P, P.b[ok[0]] + DAY_MS)))
END = to_ms("2026-12-01")
def stop_bar(j, k0, H):
    c = P.f["close"]; px0 = P.f["open"][k0, j]
    for i in range(1, H + 1):
        kd = k0 + 3 * i - 1                            # 第 i 天最後一根（收盤 = 第 i 天 00:00）
        if kd >= P.T: return None
        if np.isfinite(c[kd, j]) and c[kd, j] >= 1.5 * px0:
            return i                                   # 在 k0+3i（下一根開盤）出場
    return None
rows = []
for fam, j, k0 in ev:
    if k0 >= P.T or P.b[k0] + 30 * DAY_MS >= END: continue
    base = [trade(P, U, j, k0, H, -1) for H in (7, 14, 30)]
    if any(r is None for r in base): continue
    st = []
    for H in (7, 14, 30):
        i = stop_bar(j, k0, H)
        st.append(trade(P, U, j, k0, i, -1)[0] if i else trade(P, U, j, k0, H, -1)[0])
    rows.append({"fam": fam, "sym": P.syms[j], "day": int(P.b[k0] // DAY_MS), "無停損": float(np.mean([r[0] for r in base])), "有停損": float(np.mean(st))})
df = pd.DataFrame(rows); df["差"] = df["有停損"] - df["無停損"]
m, ci = boot_mean_ci(pd.Series(df["差"].values, index=df["day"].values), 5000, 20261212)
out = {"事件數": len(df), "差_每筆平均": m, "差_95%區間": ci, "觸發停損筆數": int((df["差"] != 0).sum()),
       "無停損": {"平均": df["無停損"].mean(), "5%分位": df["無停損"].quantile(.05), "最差5筆": sorted(df["無停損"])[:5]},
       "有停損": {"平均": df["有停損"].mean(), "5%分位": df["有停損"].quantile(.05), "最差5筆": sorted(df["有停損"])[:5]},
       "依家族": df.groupby("fam")[["無停損", "有停損"]].mean().to_dict()}
od = ROOT / "output/第二十批_停損"; od.mkdir(parents=True, exist_ok=True)
df.to_csv(od / "明細.csv", index=False); (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
