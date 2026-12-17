"""第十二批 B：P01 供給稀釋（CoinGecko 流通量，約一年）。判定窗：2025-12-20～2026-11-30（每個變體從分數有值的第一天起）。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute
from af.candidates import load_candidates
from af.runner import run_candidate, score_of
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
cs = [c for c in load_candidates(ROOT / "設定" / "families_batch21.yaml")[0] if True]
k0 = int(np.searchsorted(P.b, to_ms("2025-12-20")))
rows = (P.b % DAY_MS) == 16 * 3_600_000
nets, out = [], {"變體": {}}
for c in cs:
    sc = score_of(P, c)
    cov = (np.isfinite(sc) & U)[rows].sum(1)
    d, _ = run_candidate(P, c, U, S, k0, P.T, 1e6, cfg["costs"]["fee"], score=sc)
    d = d[d.index < to_ms("2026-12-01") // DAY_MS]
    first = d.index[d.rebal > 0].min() if (d.rebal > 0).any() else None
    d = d[d.index >= first] if first is not None else d.iloc[0:0]
    nets.append(d.net.rename(c.cid))
    out["變體"][c.cid] = {"年化": float(d.net.mean() * 365), "扣成本前": float(d.gross.mean() * 365), "資金費": float(d.funding.mean() * 365),
                         "成本": float((d.fee + d.slip).mean() * 365), "天數": len(d), "覆蓋幣數中位(最近)": float(np.median(cov[-200:]))}
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
out["家族"] = {}
for fid in sorted({c.family for c in cs}):
    s = pd.concat([n for n, c in zip(nets, cs) if c.family == fid], axis=1).mean(axis=1, skipna=True).dropna()
    m, ci = boot_mean_ci(s, 5000, 20261212)
    out["家族"][fid] = {"年化": m * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci), "天數": len(s), "和F07相關": float(s.corr(f07))}
od = ROOT / "output/第二十一批_槓桿對市值"; od.mkdir(parents=True, exist_ok=True)
(od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
