"""第二十六批：強制平倉事件後反向（事前登記_第二十六批_強制平倉事件.md）。用法：python run_batch26.py [holdout]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
import run_batch14 as A
holdout = len(sys.argv) > 1 and sys.argv[1] == "holdout"
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P = load(cfg)
U, S, _ = monthly_universe(P, month_starts("2021-07-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
o, c, oi = P.f["open"], P.f["close"], P.f["oi"]
with np.errstate(all="ignore"):
    r = c / o - 1
    doi = np.full_like(oi, np.nan); doi[:-1] = oi[1:] / oi[:-1] - 1
lo, hi = (to_ms("2022-01-01"), to_ms("2023-01-01")) if holdout else (to_ms("2023-01-01"), to_ms("2026-12-01"))
ev, last = [], {}
for k, j in zip(*np.where(U & np.isfinite(r) & np.isfinite(doi) & (doi <= -0.15) & (np.abs(r) >= 0.10))):
    t = P.b[k]
    if not (lo <= t < hi) or t - last.get(j, -1e18) < 7 * DAY_MS:
        continue
    last[j] = t
    k0 = A.first_midnight_at_or_after(P, P.b[k] + 8 * 3_600_000)
    ev.append((j, k0, 1 if r[k, j] < 0 else -1))
A.C_COIN = 0.0                                                     # 成本改用該幣級距（下面算）
recs, daily = [], {}
for j, k0, side in ev:
    if k0 + 7 * 3 >= P.T or P.b[k0] + 7 * DAY_MS >= hi:
        continue
    cc = 2 * (0.0005 + (S[k0, j] if np.isfinite(S[k0, j]) else 0.001))
    res = [A.trade(P, U, j, k0, H, side) for H in (3, 7)]
    if any(x is None for x in res):
        continue
    nets = [x[0] - cc for x in res]
    recs.append({"sym": P.syms[j], "day": int(P.b[k0] // DAY_MS), "方向": "做多（爆多）" if side > 0 else "做空（軋空）", "H3": nets[0], "H7": nets[1], "平均": float(np.mean(nets))})
    for x in res:
        for d, v in x[1].items():
            daily[d] = daily.get(d, 0.0) + v / 10 / 2
        d0 = min(x[1]) if x[1] else None
        if d0 is not None:
            daily[d0] -= cc / 10 / 2
df = pd.DataFrame(recs)
def judge(x):
    m, ci = boot_mean_ci(pd.Series(x["平均"].values, index=x["day"].values), 5000, 20261212)
    return {"事件數": len(x), "每筆平均": m, "區間": ci, "結論": verdict3(m, ci), "中位": float(x["平均"].median()), "勝率": float((x["平均"] > 0).mean())}
out = {"全部": judge(df), **{s: judge(g) for s, g in df.groupby("方向")},
       "逐年": df.groupby(pd.to_datetime(df.day * DAY_MS, unit="ms").dt.year)["平均"].agg(["mean", "count"]).to_dict()}
if not holdout:
    f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
    ds = pd.Series(daily).reindex(f07.index).fillna(0.0)
    out["每日部位年化"] = float(ds.mean() * 365); out["和F07相關"] = float(ds.corr(f07))
od = ROOT / "output" / ("第二十六批_強制平倉_2022" if holdout else "第二十六批_強制平倉"); od.mkdir(parents=True, exist_ok=True)
df.to_csv(od / "事件明細.csv", index=False); (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
