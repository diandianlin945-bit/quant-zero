"""第二十七批：上市週年／半年解鎖（事前登記_第二十七批_上市週年解鎖.md）"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
import run_batch14 as A
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text()); cfg["data"]["load_start"] = "2020-01-01"
P = load(cfg)
U, _, _ = monthly_universe(P, month_starts("2020-01-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
d1 = pd.read_parquet(ROOT / "data/d1.parquet"); pf = d1.groupby("sym").open_time.min()
import json as _j
sp = _j.loads((ROOT / "影子盤/事件型/_快取/首日.json").read_text())["spot"] if (ROOT / "影子盤/事件型/_快取/首日.json").exists() else {}
si = {s: j for j, s in enumerate(P.syms)}
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
out = {}
for fam, off in (("Y12", 358), ("Y06", 176)):
    for per, lo, hi in (("練習期", "2023-01-01", "2026-12-01"), ("保留考", "2021-01-01", "2023-01-01")):
        recs, daily = [], {}
        for s, t in pf.items():
            if s not in si or t < to_ms("2020-02-01"):
                continue
            fs = sp.get(s)
            if fs is not None and abs(to_ms(fs) - t) > 30 * DAY_MS:
                continue
            k0 = int(np.searchsorted(P.b, t + off * DAY_MS))
            j = si[s]
            if k0 >= P.T or not (to_ms(lo) <= P.b[k0] < to_ms(hi)) or P.b[k0] + 14 * DAY_MS >= to_ms(hi) or not U[k0, j]:
                continue
            res = [A.trade(P, U, j, k0, H, -1) for H in (7, 14)]
            if any(x is None for x in res):
                continue
            recs.append({"sym": s, "day": int(P.b[k0] // DAY_MS), "平均": float(np.mean([x[0] for x in res]))})
            for x in res:
                for d, v in x[1].items():
                    daily[d] = daily.get(d, 0.0) + v / 10 / 2
        df = pd.DataFrame(recs)
        if len(df) < 5:
            out[f"{fam}_{per}"] = {"事件數": len(df)}; continue
        m, ci = boot_mean_ci(pd.Series(df["平均"].values, index=df["day"].values), 5000, 20261212)
        o = {"事件數": len(df), "每筆平均": m, "區間": ci, "結論": verdict3(m, ci), "中位": float(df["平均"].median()), "勝率": float((df["平均"] > 0).mean())}
        if per == "練習期":
            o["和F07相關"] = float(pd.Series(daily).reindex(f07.index).fillna(0).corr(f07))
            o["逐年"] = df.groupby(pd.to_datetime(df.day * DAY_MS, unit="ms").dt.year)["平均"].agg(["mean", "count"]).to_dict()
        out[f"{fam}_{per}"] = o
od = ROOT / "output/第二十七批_週年解鎖"; od.mkdir(parents=True, exist_ok=True)
(od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps({k: v for k, v in out.items() if "練習期" in k}, ensure_ascii=False, indent=1, default=float))
