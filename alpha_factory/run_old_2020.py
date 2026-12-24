"""舊點子 2020～2022 再考＋F07 診斷（事前登記_舊點子2020-2022再考.md）。"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.candidates import Candidate
from af.runner import run_candidate, score_of
from af.library_v3 import library
from af.replay import boot_mean_ci
from cm.scoring import week_codes, boot_weights, _agg
G = {}
def init():
    cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text()); cfg["data"].update(load_start="2020-01-01", data_end="2023-01-02")
    P = load(cfg); U, S, _ = monthly_universe(P, month_starts("2020-02-01", "2023-01-01"), cfg["universe"], cfg["costs"]["slippage_tiers"])
    G.update(P=P, U=U, S=S, fee=cfg["costs"]["fee"], k0=int(np.searchsorted(P.b, to_ms("2020-03-01"))))
def work(a):
    fam, fn, L, seed = a; P = G["P"]; c = Candidate(fam, fam, "", "", "", "1d_buf", fn, L, 20, "x", "", ())
    sc = score_of(P, c)
    if seed is not None: 
        U = G["U"]; rng = np.random.default_rng(seed); q = rng.permutation(P.C); fill = sc[:, q]
        # 對調後宇宙內沒分數的幣補隨機值，確保檔數相同
        sc = np.where(np.isfinite(sc), np.where(np.isfinite(fill), fill, rng.normal(0, .02, P.C)), np.nan)
    k1 = P.T if seed is None else int(np.searchsorted(P.b, to_ms("2022-01-01")))
    return a, run_candidate(P, c, G["U"], G["S"], G["k0"], k1, 1e6, G["fee"], score=sc)[0].net
def ci(x, lv):
    code = week_codes(x.index.values * DAY_MS, int(x.index.values.min() * DAY_MS)); W = boot_weights(code.max() + 1, 20261224, 20000)
    m = (W @ _agg(code, x.values)) / (W @ _agg(code, np.ones(len(x)))); return [float(v * 365) for v in np.percentile(m, [50 - lv / 2, 50 + lv / 2])]
cut = lambda x, a, z: x[(x.index >= to_ms(a) // DAY_MS) & (x.index < to_ms(z) // DAY_MS)]
if __name__ == "__main__":
    lib = library(); jobs = [(k, lib[k][1], L, None) for k in ("F02", "F09", "F10", "E01", "N03", "N05") for L in lib[k][2]]
    jobs += [("F07", "taker_imbalance", 3, None)] + [("null", "taker_imbalance", 3, s) for s in range(40)]
    with Pool(4, initializer=init) as p: res = p.map(work, jobs, chunksize=1)
    R = {}
    for k in ("F02", "F09", "F10", "E01", "N03", "N05"):
        x = pd.concat([d for a, d in res if a[0] == k], axis=1).mean(axis=1); x = cut(x, "2020-03-01", "2023-01-01"); y = cut(x, "2020-03-01", "2022-01-01")
        c = ci(x, 100 - 5 / 6); ok = c[0] > 0 and y.mean() > 0
        R[k] = {"名稱": lib[k][0], "2020-03～2022-12年化": x.mean() * 365, "99.17%區間": c, "2020-21年化": y.mean() * 365, "2022年化": cut(x, "2022-01-01", "2023-01-01").mean() * 365,
                "夏普": x.mean() / x.std() * 365 ** .5, "結論": "復活" if ok else "結案"}
    f = [d for a, d in res if a[0] == "F07"][0]; z = cut(f, "2021-01-01", "2023-01-01"); m = cut(f, "2020-03-01", "2022-01-01")
    nl = [cut(d, "2020-03-01", "2022-01-01").mean() * 365 for a, d in res if a[0] == "null"]
    R["F07診斷"] = {"2021+2022年化": z.mean() * 365, "95%": ci(z, 95), "去掉最好10天_2020-21年化": m.sort_values().iloc[:-10].sum() / len(m) * 365,
                  "隨機分數40次": {"平均": np.mean(nl), "標準差": np.std(nl), "最大": max(nl), "真實": m.mean() * 365}}
    od = ROOT / "output/F07_2020再考"; (od / "舊點子再考.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float)); print(json.dumps(R, ensure_ascii=False, indent=0, default=float))
