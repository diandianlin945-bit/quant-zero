"""第三十二批：週末反轉（事前登記_第三十二批_週末反轉.md）。"""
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
C = P.f["close"][rows]; Ud = U[rows]; Sd = S[rows]
fund = np.nan_to_num(P.f["fund"])
F = np.zeros_like(C)
for a in range(len(rows) - 1):
    F[a] = fund[rows[a] + 1:rows[a + 1] + 1].sum(axis=0)
days = P.b[rows] // DAY_MS
dates = pd.to_datetime(days * DAY_MS, unit="ms")          # C[t] = 該日 24:00 收盤
fee = cfg["costs"]["fee"]
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
n = len(rows)


def run(decide_dow, lookback, hold, N):
    """decide_dow：決策日收盤那一天的星期（週日=6 → 週一 00:00 決策）。"""
    net = np.zeros(n)
    for t in range(lookback, n - 1):
        if dates[t].dayofweek != decide_dow:
            continue
        past = C[t] / C[t - lookback] - 1
        ok = Ud[t] & np.isfinite(past)
        cs = np.where(ok)[0]
        if len(cs) < 2 * N:
            continue
        o = cs[np.argsort(past[cs])]; lg, sh = o[:N], o[-N:]
        cost = lambda c: fee + (Sd[t, c] if np.isfinite(Sd[t, c]) else 0.001)
        c_all = np.mean([cost(c) for c in lg]) + np.mean([cost(c) for c in sh])
        net[t] -= c_all; alive_l, alive_s = lg.copy(), sh.copy()
        for h in range(hold):
            a = t + h
            if a + 1 >= n:
                break
            rl = C[a + 1, lg] / C[a, lg] - 1; rs = C[a + 1, sh] / C[a, sh] - 1
            rl = np.where(np.isfinite(rl), rl, 0.0); rs = np.where(np.isfinite(rs), rs, 0.0)
            net[a + 1] += rl.mean() - F[a, lg].mean() - (rs.mean() - F[a, sh].mean())
        if t + hold < n:
            net[min(t + hold, n - 1)] -= c_all
    return pd.Series(net, index=days)


def stats(x, practice):
    mm, ci = boot_mean_ci(x, 5000, 20261212)
    o = {"年化": mm * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(mm, ci),
         "夏普": float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else 0.0,
         "逐年": {str(yy): float(g.mean() * 365) for yy, g in x.groupby(pd.to_datetime(x.index * DAY_MS, unit="ms").year)}}
    if practice:
        o["和F07相關"] = float(x.corr(f07.reindex(x.index)))
    return o

V = {"主版_週末_持7天_每邊10": (6, 2, 7, 10), "週末_持1天_每邊10": (6, 2, 1, 10), "週末_持7天_每邊20": (6, 2, 7, 20),
     "對照_週三至五_持7天_每邊10": (4, 2, 7, 10)}
out = {}
for k, (dw, lb, h, N) in V.items():
    s = run(dw, lb, h, N); out[k] = {}
    for nm, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
        m = (s.index >= to_ms(a) // DAY_MS) & (s.index < to_ms(b) // DAY_MS)
        out[k][nm] = stats(s[m], nm == "練習期")
od = ROOT / "output/第三十二批_週末反轉"; od.mkdir(parents=True, exist_ok=True)
(od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
for k, v in out.items():
    p = v["練習期"]
    print(k, f"{p['年化']*100:+.1f}% ({p['區間'][0]*100:+.0f},{p['區間'][1]*100:+.0f}) {p['結論']} 夏普{p['夏普']:.2f} F07相關{p['和F07相關']:.2f} 逐年", {y: round(r*100, 1) for y, r in p['逐年'].items()})
