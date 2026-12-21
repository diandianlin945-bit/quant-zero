"""第三十批：大盤趨勢擇時（事前登記_第三十批_大盤趨勢擇時.md）。"""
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
dates = pd.to_datetime(days * DAY_MS, unit="ms")
fee = cfg["costs"]["fee"]
syms = list(P.syms)
qv = P.d1_qv; qd = P.d1_day
f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
R1 = np.full_like(C, np.nan); R1[1:] = C[1:] / C[:-1] - 1          # R1[t] = 第 t-1 天收→第 t 天收

def run_asset(cols_by_day, L):
    """cols_by_day[t] = 當天要看的幣（籃子），等權。回傳 (擇時淨, 持有淨)"""
    n = len(rows); net = np.zeros(n); hold = np.zeros(n); prev = None
    for t in range(L, n - 1):
        cs = cols_by_day[t]
        if cs is None or len(cs) == 0:
            continue
        past = C[t, cs] / C[t - L, cs] - 1
        ok = np.isfinite(past) & np.isfinite(C[t + 1, cs])
        if not ok.any():
            continue
        cs = cs[ok]; sig = np.nanmean(past[ok]) > 0
        r = np.nanmean(C[t + 1, cs] / C[t, cs] - 1); fr = np.nanmean(F[t, cs])
        sl = np.nanmean([fee + (Sd[t, c] if np.isfinite(Sd[t, c]) else 0.001) for c in cs])
        hold[t + 1] += r - fr
        if sig != prev and prev is not None:
            net[t] -= sl
        if sig:
            net[t + 1] += r - fr
        prev = sig
    return pd.Series(net, index=days), pd.Series(hold, index=days)

def stats(x, practice):
    mm, ci = boot_mean_ci(x, 5000, 20261212)
    o = {"年化": mm * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(mm, ci),
         "夏普": float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else 0.0,
         "逐年": {str(yy): float(g.mean() * 365) for yy, g in x.groupby(pd.to_datetime(x.index * DAY_MS, unit="ms").year)}}
    if practice:
        o["和F07相關"] = float(x.corr(f07.reindex(x.index)))
    return o

n = len(rows)
btc = [np.array([syms.index("BTCUSDT")])] * n
eth = [np.array([syms.index("ETHUSDT")])] * n
top = [None] * n; cur = None; curm = None
for t in range(n):
    m = (dates[t].year, dates[t].month)
    if m != curm:
        cand = np.where(Ud[t])[0]
        dk = np.searchsorted(qd, days[t]); vol = np.nanmean(qv[max(0, dk - 30):dk][:, cand], axis=0) if len(cand) else []
        cur = cand[np.argsort(-np.nan_to_num(vol))][:10] if len(cand) else None; curm = m
    top[t] = cur
out = {}
for an, cb in (("BTC", btc), ("ETH", eth), ("前10籃", top)):
    for L in (20, 60, 120):
        s, h = run_asset(cb, L); k = f"{an}_L{L}"; out[k] = {}
        for nm, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
            msk = (s.index >= to_ms(a) // DAY_MS) & (s.index < to_ms(b) // DAY_MS)
            out[k][nm] = stats(s[msk], nm == "練習期"); out[k][nm + "_一直持有"] = stats(h[msk], False)
od = ROOT / "output/第三十批_大盤趨勢擇時"; od.mkdir(parents=True, exist_ok=True)
(od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
for k, v in out.items():
    p, hp = v["練習期"], v["練習期_一直持有"]
    print(k, f"擇時 {p['年化']*100:+.1f}% ({p['區間'][0]*100:+.0f},{p['區間'][1]*100:+.0f}) {p['結論']} 夏普{p['夏普']:.2f} | 持有 {hp['年化']*100:+.1f}% 夏普{hp['夏普']:.2f} | F07相關 {p['和F07相關']:.2f}")
