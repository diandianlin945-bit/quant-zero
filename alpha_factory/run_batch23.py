"""第二十三批：期現套利（事前登記_第二十三批_期現套利.md）。用法：python run_batch23.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = np.where((P.b % DAY_MS) == 16 * 3_600_000)[0]
fund = np.where(np.isfinite(P.f["close"]), P.f["fund"], np.nan)
perp, spot = P.f["close"], P.f["spot"]
F_SPOT, F_PERP = 0.0010, 0.0005
def run(L):
    fs = pd.DataFrame(fund).rolling(L * 3, min_periods=L * 3).sum().values
    held, out = set(), {}
    for a, k in enumerate(rows[:-1]):
        k2 = rows[a + 1]
        ok = U[k] & np.isfinite(spot[k]) & np.isfinite(perp[k]) & np.isfinite(fs[k])
        idx = np.where(ok)[0]
        order = idx[np.argsort(-fs[k, idx], kind="stable")]
        top20 = set(order[:20].tolist())
        keep = [j for j in order if j in held and j in top20 and fs[k, j] > 0][:10]
        for j in order:
            if len(keep) >= 10: break
            if j not in keep and fs[k, j] > 0: keep.append(j)
        new = set(keep)
        w = 0.1
        cost = 0.0
        for j in new ^ held:                                   # 進或出：兩腿各收一次
            sl = S[k, j] if np.isfinite(S[k, j]) else 0.001
            cost += w * 0.5 * (F_SPOT + sl) + w * 0.5 * (F_PERP + sl)
        pnl = 0.0
        for j in new:
            if not (np.isfinite(perp[k2, j]) and np.isfinite(spot[k2, j])):
                continue                                       # 下架：當天損益記 0、隔天出場
            basis = (spot[k2, j] / spot[k, j] - 1) - (perp[k2, j] / perp[k, j] - 1)
            pnl += w * 0.5 * basis + w * 0.5 * np.nansum(fund[k + 1:k2 + 1, j])
        out[int(P.b[k2] // DAY_MS)] = (pnl - cost, pnl - 2 * cost, len(new))
        held = new
    return pd.DataFrame(out, index=["net", "net2", "n"]).T
res = {L: run(L) for L in (3, 7)}
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
summ = {}
for nm, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
    s = pd.concat([res[L].net for L in res], axis=1).mean(axis=1); s2 = pd.concat([res[L].net2 for L in res], axis=1).mean(axis=1)
    m_ = (s.index >= to_ms(a) // DAY_MS) & (s.index < to_ms(b) // DAY_MS); s, s2 = s[m_], s2[m_]
    m, ci = boot_mean_ci(s, 5000, 20261212); m2, ci2 = boot_mean_ci(s2, 5000, 20261212)
    cum = s.cumsum()
    summ[nm] = {"年化": m * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci), "成本加倍年化": m2 * 365,
                "夏普": float(s.mean() / s.std() * np.sqrt(365)), "最大回撤": float((cum - cum.cummax()).min()),
                "逐年": {str(y): float(g.mean() * 365) for y, g in s.groupby(pd.to_datetime(s.index * DAY_MS, unit="ms").year)},
                "變體": {f"L{L}": float(res[L].net[m_].mean() * 365) for L in res}, "平均持有檔數": float(np.mean([res[L].n[m_].mean() for L in res]))}
    if nm == "練習期":
        summ[nm]["和F07相關"] = float(s.corr(f07.reindex(s.index)))
od = ROOT / "output/第二十三批_期現套利"; od.mkdir(parents=True, exist_ok=True)
(od / "結果.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
print(json.dumps(summ["練習期"], ensure_ascii=False, indent=1, default=float))
