"""第九批：F07 穩健度格點與實盤規模（事前登記_第九批_穩健度與實盤規模.md）。用法：python run_batch9.py 輸出資料夾"""
import sys, os, json, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute, checks
from af.signals import taker_imbalance
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
_G = {}
def _init(cfg):
    _G["cfg"] = cfg; _G["P"], _G["U"], _G["S"], _ = precompute.setup(cfg)
def one(args):
    L, n, w, cap = args
    cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    sc = taker_imbalance(P, L)
    rows = decision_mask(P, "1d")
    W = buffered_targets(sc, U, np.isfinite(P.f["close"]), n, rows, width=w)
    k0 = int(np.searchsorted(P.b, to_ms("2023-01-01")))
    eng = run(P, W, k0, P.T, cap, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
    d = daily(eng, P, rows); d = d[(d.index >= to_ms("2023-01-01") // DAY_MS) & (d.index < to_ms("2026-12-01") // DAY_MS)]
    m, ci = boot_mean_ci(d.net, 5000, 20261212)
    tried = len(eng.fills) + len(eng.rejected)
    return dict(L=L, n=n, 寬度=w, 資金=cap, 年化=m * 365, 下界=ci[0] * 365, 上界=ci[1] * 365, 結論=verdict3(m, ci), 夏普=checks.sharpe_d(d.net),
                成本=float((d.fee + d.slip).mean() * 365), 下不了比例=len(eng.rejected) / tried if tried else 0.0)
if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    grid = [(L, n, w, 1e6) for L, n, w in itertools.product([1, 2, 3, 5, 7], [10, 15, 20, 30], [1.5, 2.0, 3.0])]
    caps = [(3, 20, 2.0, c) for c in (1e6, 1e5, 1.5e4, 1500)]
    with Pool(4, initializer=_init, initargs=(cfg,)) as p:
        g = p.map(one, grid, chunksize=1); c = p.map(one, caps, chunksize=1)
    gd = pd.DataFrame(g); cd = pd.DataFrame(c)
    gd.to_csv(out / "穩健度格點.csv", index=False); cd.to_csv(out / "實盤規模.csv", index=False)
    pos = float((gd.年化 > 0).mean()); med = float(gd.年化.median())
    verdict = "穩健" if pos >= 0.8 and med > 0 else ("像是挑到幸運的一組" if pos < 0.5 else "部分穩健")
    summ = {"格點數": len(gd), "年化>0比例": pos, "年化中位數": med, "判讀": verdict, "通過組數": int((gd.結論 == "通過").sum()),
            "依L": gd.groupby("L").年化.median().to_dict(), "依n": gd.groupby("n").年化.median().to_dict(), "依寬度": gd.groupby("寬度").年化.median().to_dict(),
            "實盤規模": c}
    (out / "摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
