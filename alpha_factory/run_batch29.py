"""第二十九批：配對交易距離法（事前登記_第二十九批_配對交易.md）。用法：python run_batch29.py [z進場]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
ZIN = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = np.where((P.b % DAY_MS) == 16 * 3_600_000)[0]
C = P.f["close"][rows]; Ud = U[rows]; Sd = S[rows]
fund = np.nan_to_num(P.f["fund"])
F = np.zeros_like(C)
for a in range(len(rows) - 1):
    F[a] = fund[rows[a] + 1:rows[a + 1] + 1].sum(axis=0)      # 第 a 天收盤→第 a+1 天收盤之間的資金費
days = P.b[rows] // DAY_MS
dates = pd.to_datetime(days * DAY_MS, unit="ms")
qv = P.d1_qv; qd = P.d1_day
net = np.zeros(len(rows)); W = 1 / 20
fee = cfg["costs"]["fee"]
months = sorted(set(zip(dates.year, dates.month)))
for (y, m) in months:
    idx = np.where((dates.year == y) & (dates.month == m))[0]
    a0 = idx[0]
    if a0 < 121:
        continue
    k = rows[a0]
    cand = np.where(Ud[a0])[0]
    dk = np.searchsorted(qd, days[a0])
    vol = np.nanmean(qv[max(0, dk - 30):dk][:, cand], axis=0)
    cand = cand[np.argsort(-np.nan_to_num(vol))][:40]
    win = C[a0 - 120:a0 + 1][:, cand]
    ok = np.all(np.isfinite(win), axis=0) & (win[0] > 0)
    cand, win = cand[ok], win[:, ok]
    nz = np.log(win / win[0])
    pairs = []
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            pairs.append((float(((nz[:, i] - nz[:, j]) ** 2).sum()), i, j))
    pairs.sort(); cnt = {}; sel = []
    for d, i, j in pairs:
        if cnt.get(i, 0) < 3 and cnt.get(j, 0) < 3:
            sel.append((i, j)); cnt[i] = cnt.get(i, 0) + 1; cnt[j] = cnt.get(j, 0) + 1
        if len(sel) == 10:
            break
    for i, j in sel:
        A, B = cand[i], cand[j]
        sp = nz[:, i] - nz[:, j]; mu, sd = sp.mean(), sp.std()
        pos, age = 0, 0
        for t in idx:
            if t + 1 >= len(rows):
                break
            if not (np.isfinite(C[t, A]) and np.isfinite(C[t, B]) and np.isfinite(C[t + 1, A]) and np.isfinite(C[t + 1, B])):
                if pos:
                    net[t] -= W * 2 * (fee + 0.001); pos = 0
                continue
            z = (np.log(C[t, A] / win[0, i]) - np.log(C[t, B] / win[0, j]) - mu) / sd
            last = (t == idx[-1])
            cA = fee + (Sd[t, A] if np.isfinite(Sd[t, A]) else 0.001); cB = fee + (Sd[t, B] if np.isfinite(Sd[t, B]) else 0.001)
            if pos and (abs(z) < 0.5 or age >= 20 or last):
                net[t] -= W * (cA + cB); pos = 0
            if not pos and abs(z) > ZIN and not last:
                pos = -1 if z > 0 else 1; age = 0          # pos=+1：做多 A、做空 B
                net[t] -= W * (cA + cB)
            if pos:
                rA = C[t + 1, A] / C[t, A] - 1; rB = C[t + 1, B] / C[t, B] - 1
                net[t + 1] += W * pos * (rA - rB) - W * pos * (F[t, A] - F[t, B])
                age += 1
s = pd.Series(net, index=days)
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
out = {"z進場": ZIN}
for nm, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
    x = s[(s.index >= to_ms(a) // DAY_MS) & (s.index < to_ms(b) // DAY_MS)]
    mm, ci = boot_mean_ci(x, 5000, 20261212)
    out[nm] = {"年化": mm * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(mm, ci), "夏普": float(x.mean() / x.std() * np.sqrt(365)),
               "逐年": {str(yy): float(g.mean() * 365) for yy, g in x.groupby(pd.to_datetime(x.index * DAY_MS, unit="ms").year)}}
    if nm == "練習期":
        out[nm]["和F07相關"] = float(x.corr(f07.reindex(x.index)))
od = ROOT / "output/第二十九批_配對交易"; od.mkdir(parents=True, exist_ok=True)
(od / f"結果_z{ZIN}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
s.to_frame("net").to_parquet(od / f"逐日_z{ZIN}.parquet")
print(json.dumps(out["練習期"], ensure_ascii=False, indent=1, default=float))
