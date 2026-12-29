"""F07 改良四式（事前登記_F07改良四式.md）。用法：python run_f07_improve.py"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute, checks
from af.signals import taker_imbalance, _df, _xs_rank, _ret_bars, BARS_PER_DAY
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms, DAY_MS
from cm.scoring import week_codes, boot_weights, _agg
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d"); trading = np.isfinite(P.f["close"]); n3 = 3 * BARS_PER_DAY; n30 = 30 * BARS_PER_DAY
base = taker_imbalance(P, 3)

def w_invvol(W):
    c = _df(P.f["close"]); dr = c.div(c.shift(BARS_PER_DAY)).sub(1.0)          # 日報酬（每根都算一次，取 30 天）
    vol = dr.rolling(n30, min_periods=n30 // 2).std().values
    W2 = np.zeros_like(W)
    for k in np.where(rows)[0]:
        for sgn in (1, -1):
            idx = np.where(np.sign(W[k]) == sgn)[0]
            if len(idx) == 0: continue
            v = vol[k, idx]; med = np.nanmedian(v) if np.isfinite(v).any() else 1.0
            v = np.where(np.isfinite(v) & (v > 0), v, med); iv = 1.0 / v
            w = iv / iv.sum()
            cap = 3.0 / len(idx)
            for _ in range(10):                                                # 上限 3 倍等權，超出的重分配
                over = w > cap
                if not over.any(): break
                ex = (w[over] - cap).sum(); w[over] = cap
                w[~over] += ex * w[~over] / w[~over].sum()
            W2[k, idx] = sgn * 0.5 * w
    return W2

def score_B():
    tb, qv = _df(P.f["tbq"]), _df(P.f["qv"])
    with np.errstate(all="ignore"):
        r1 = (tb.rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum() / qv.rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum())
    mu = r1.rolling(n30, min_periods=n30 // 2).mean(); sd = r1.rolling(n30, min_periods=n30 // 2).std()
    with np.errstate(all="ignore"):
        return ((pd.DataFrame(base + 0.5) - mu) / sd.where(sd > 0)).values

def score_C():
    ret = _ret_bars(P, n3); out = np.full_like(base, np.nan)
    for k in np.where(rows)[0]:
        m = U[k] & np.isfinite(base[k]) & np.isfinite(ret[k])
        if m.sum() < 10: continue
        x = ret[k, m]; y = base[k, m]; x = np.clip(x, *np.percentile(x, [1, 99]))
        b = np.cov(x, y)[0, 1] / max(x.var(), 1e-12); out[k, m] = y - y.mean() - b * (x - x.mean())
    return out

def score_D():
    f = np.where(trading, P.f["fund"], np.nan)
    f3 = _df(f).rolling(n3, min_periods=n3).sum().values
    a = np.where(U, base, np.nan); b = np.where(U & np.isfinite(base), f3, np.nan)
    return _xs_rank(a) - _xs_rank(b)

variants = {"原版": (base, None), "A 波動反比權重": (base, w_invvol), "B 相對自己平常": (score_B(), None), "C 價格還沒反映": (score_C(), None), "D 避開貴的資金費": (score_D(), None)}
res = {}
for tag, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
    k0 = int(np.searchsorted(P.b, to_ms(a))); D = {}
    for nm, (sc, post) in variants.items():
        W = buffered_targets(sc, U, trading, 20, rows)
        if post: W = post(W)
        eng = run(P, W, k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
        d = daily(eng, P, rows); D[nm] = d[(d.index >= to_ms(a) // DAY_MS) & (d.index < to_ms(b) // DAY_MS)]
    o = D["原版"].net; res[tag] = {}
    codes = week_codes(o.index.values * DAY_MS, int(o.index.values.min() * DAY_MS)); Wb = boot_weights(codes.max() + 1, 20261212, 5000)
    den = Wb @ _agg(codes, np.ones(len(o)))
    for nm, d in D.items():
        x = d.net; eq = (1 + x).cumprod(); diff = (x - o).fillna(0)
        bm = (Wb @ _agg(codes, diff.values)) / den
        res[tag][nm] = {"年化": float(x.mean() * 365), "夏普": checks.sharpe_d(x.values), "最大回撤": float((eq / eq.cummax() - 1).min()),
                        "成本": float((d.fee + d.slip).mean() * 365), "資金費": float(d.funding.mean() * 365), "與原版相關": float(np.corrcoef(x, o)[0, 1]),
                        "差年化": float(diff.mean() * 365), "差_98.75%下界": float(np.percentile(bm, 1.25) * 365), "差_95%區間": [float(np.percentile(bm, 2.5) * 365), float(np.percentile(bm, 97.5) * 365)]}
out = ROOT / "output" / "F07改良四式"; out.mkdir(parents=True, exist_ok=True)
(out / "摘要.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for tag in res:
    print("==", tag)
    for nm, v in res[tag].items(): print(f"{nm:12s} 年化{v['年化']:+.3f} 夏普{v['夏普']:.2f} 回撤{v['最大回撤']:+.2f} 成本{v['成本']:+.3f} 資金費{v['資金費']:+.3f} 相關{v['與原版相關']:.2f} 差{v['差年化']:+.3f} 下界{v['差_98.75%下界']:+.3f}")
