"""第二十九批：真實強制平倉（事前登記_第二十九批_真實爆倉.md）。用法：python run_batch29.py"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute, checks
from af.signals import taker_imbalance, _df, BARS_PER_DAY
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms, DAY_MS
from cm.scoring import week_codes, boot_weights, _agg
from run_batch14 import trade
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d"); trading = np.isfinite(P.f["close"]); c = P.f["close"]
LL, LS = P.f["liq_ll"] * c, P.f["liq_ls"] * c                       # 名目金額（只有每日最後一根有值）
has = np.isfinite(_df(LL).rolling(30 * BARS_PER_DAY, min_periods=1).sum().values)   # 該幣有強平資料（倖存宇宙）
Uz = U & has
def roll(a, L): return _df(np.nan_to_num(a)).rolling(L * BARS_PER_DAY, min_periods=1).sum().values
def q01(L):
    a, b = roll(LL, L), roll(LS, L)
    with np.errstate(all="ignore"): return np.where(has & (a + b > 0), (a - b) / (a + b), np.nan)
def q02(L):
    qv = _df(P.f["qv"]).rolling(L * BARS_PER_DAY, min_periods=L * BARS_PER_DAY).sum().values
    with np.errstate(all="ignore"): return np.where(has & (qv > 0), -(roll(LL, L) + roll(LS, L)) / qv, np.nan)
fams = {"Q01 爆倉失衡": [q01(L) for L in (1, 3, 7)], "Q02 爆倉強度": [q02(L) for L in (3, 7)]}
f07 = taker_imbalance(P, 3)
def sim(sc, Um, a, b):
    k0 = int(np.searchsorted(P.b, to_ms(a)))
    eng = run(P, buffered_targets(sc, Um, trading, 20, rows), k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
    d = daily(eng, P, rows); return d[(d.index >= to_ms(a) // DAY_MS) & (d.index < to_ms(b) // DAY_MS)]
def boot(x):
    x = x.dropna(); codes = week_codes(x.index.values * DAY_MS, int(x.index.values.min() * DAY_MS)); W = boot_weights(codes.max() + 1, 20261212, 5000)
    m = (W @ _agg(codes, x.values)) / (W @ _agg(codes, np.ones(len(x))))
    return dict(年化=float(x.mean() * 365), 下界95=float(np.percentile(m, 2.5) * 365), 上界95=float(np.percentile(m, 97.5) * 365), 下界9917=float(np.percentile(m, 100 / 120) * 365))
def label(r): return "通過" if r["下界9917"] > 0 else "初步通過" if r["下界95"] > 0 else "無法判定" if r["年化"] > 0 else "未通過"
PR, HO = ("2023-01-01", "2026-12-01"), ("2022-01-01", "2023-01-01")
res = {"宇宙內有強平資料的幣數中位": {"練習期": int(np.median(Uz[(P.b >= to_ms(PR[0])) & rows].sum(1))), "2022": int(np.median(Uz[(P.b >= to_ms(HO[0])) & (P.b < to_ms(HO[1])) & rows].sum(1)))}}
base = {t: sim(f07, U, *p).net for t, p in (("練習期", PR), ("2022", HO))}
basez = {t: sim(f07, Uz, *p).net for t, p in (("練習期", PR), ("2022", HO))}
res["F07 對照"] = {t: {"全宇宙年化": float(base[t].mean() * 365), "只留有強平資料的幣年化": float(basez[t].mean() * 365)} for t in base}
for fam, scs in fams.items():
    out = {}
    for dname, sg in (("順向（高分做多）", 1), ("反向", -1)):
        ds = [sim(sg * s, Uz, *PR) for s in scs]; net = pd.concat([d.net for d in ds], axis=1).mean(1)
        r = boot(net); r["結論"] = label(r); r["成本"] = float(np.mean([(d.fee + d.slip).mean() * 365 for d in ds])); r["扣成本前"] = float(np.mean([(d.gross + d.funding).mean() * 365 for d in ds]))
        r["和F07相關"] = float(np.corrcoef(net, base["練習期"].reindex(net.index).fillna(0))[0, 1]); out[dname] = r
    best = max(out, key=lambda k: out[k]["年化"]); sg = 1 if best.startswith("順") else -1
    if out[best]["年化"] > 0:
        net = pd.concat([sim(sg * s, Uz, *HO).net for s in scs], axis=1).mean(1); h = boot(net); out["2022（" + best + "）"] = h
    res[fam] = out
# Q03 事件
qv30 = _df(P.f["qv"]).rolling(30 * BARS_PER_DAY, min_periods=15 * BARS_PER_DAY).sum().values / 30
for nm, L_, side in (("Q03 多單投降後做多", LL, 1), ("Q03 空單投降後做空", LS, -1)):
    with np.errstate(all="ignore"): x = np.where(rows[:, None] & Uz, L_ / qv30, np.nan)
    xd = _df(x[rows]); p99 = xd.rolling(90, min_periods=45).quantile(0.99).shift(1).values; rk = xd.rank(axis=1, ascending=False).values
    kd = np.where(rows)[0]; hit = (xd.values > p99) & (rk <= 3)
    out = {}
    for t, (a, b) in (("練習期", PR), ("2022", HO)):
        recs, days = [], {}
        for i, j in zip(*np.where(hit)):
            k0 = kd[i] + 1
            if not (to_ms(a) <= P.b[kd[i]] < to_ms(b)): continue
            tr = trade(P, U, j, k0, 3, side)
            if tr is None: continue
            recs.append(tr[0])
            for dd, v in tr[1].items(): days[dd] = days.get(dd, 0) + v / 10
        r = np.array(recs)
        if len(r) < 5: out[t] = {"筆數": len(r)}; continue
        rng = np.random.default_rng(20261212); bm = np.array([rng.choice(r, len(r)).mean() for _ in range(5000)])
        out[t] = {"筆數": len(r), "每筆平均": float(r.mean()), "中位": float(np.median(r)), "勝率": float((r > 0).mean()), "下界95": float(np.percentile(bm, 2.5)), "上界95": float(np.percentile(bm, 97.5)), "下界9917": float(np.percentile(bm, 100 / 120))}
        if t == "練習期":
            ds = pd.Series(days); out[t]["和F07相關"] = float(np.corrcoef(ds.reindex(base[t].index).fillna(0), base[t])[0, 1]); out[t]["資金十分之一年化"] = float(ds.sum() / len(base[t]) * 365)
    res[nm] = out
o = ROOT / "output" / "第二十九批_真實爆倉"; o.mkdir(parents=True, exist_ok=True)
(o / "摘要.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
