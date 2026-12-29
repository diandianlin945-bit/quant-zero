"""第三十四批：跨交易所持倉與資金費率（事前登記_第三十四批_跨交易所.md）。用法：python run_batch34.py"""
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
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d"); trading = np.isfinite(P.f["close"]); c = P.f["close"]
def last(a): return _df(a).ffill(limit=BARS_PER_DAY - 1).values        # 日資料只在每日最後一根有值 → 補滿當天
oa, ob, oo = (last(P.f["x_oi_" + k]) for k in "abo"); fa, fb, fo = (P.f["x_fr_" + k] for k in "abo")
ext = np.nan_to_num(ob) + np.nan_to_num(oo); has = np.isfinite(oa) & (ext > 0)
Uz = U & has
def lag(a, L): return _df(a).shift(L * BARS_PER_DAY).values
with np.errstate(all="ignore"):
    share = np.where(has, oa / (oa + ext), np.nan); extv = np.where(ext > 0, ext, np.nan)
def x01(L): return share - lag(share, L)
def x03(L):
    with np.errstate(all="ignore"): return np.where(has, np.log(extv / lag(extv, L)), np.nan)
def rk(a): return _df(np.where(U, a, np.nan)).rank(axis=1, pct=True).values
ra, rb, ro = rk(fa), rk(fb), rk(fo)
with np.errstate(all="ignore"): sp = ra - np.nanmean(np.stack([rb, ro]), axis=0)
def x02(L): return last(_df(sp).rolling(L * BARS_PER_DAY, min_periods=1).mean().values) * np.where(has, 1, np.nan)
fams = {"X01 幣安持倉占比變化": [x01(L) for L in (3, 7)], "X02 資金費率排名差": [x02(L) for L in (1, 3)], "X03 外所持倉成長": [x03(L) for L in (3, 7)]}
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
res = {"宇宙內有外所資料的幣數中位": {"練習期": int(np.median(Uz[(P.b >= to_ms(PR[0])) & rows].sum(1))), "2022": int(np.median(Uz[(P.b >= to_ms(HO[0])) & (P.b < to_ms(HO[1])) & rows].sum(1)))}}
base = {t: sim(f07, U, *p).net for t, p in (("練習期", PR), ("2022", HO))}
basez = {t: sim(f07, Uz, *p).net for t, p in (("練習期", PR), ("2022", HO))}
res["F07 對照"] = {t: {"全宇宙年化": float(base[t].mean() * 365), "只留有外所資料的幣年化": float(basez[t].mean() * 365)} for t in base}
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
o = ROOT / "output" / "第三十四批_跨交易所"; o.mkdir(parents=True, exist_ok=True)
(o / "摘要.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
