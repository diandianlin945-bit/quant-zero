"""第十批：2022 驗參數（事前登記_第十批_2022驗參數.md）"""
import sys, json, itertools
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
def _init(cfg): _G["cfg"] = cfg; _G["P"], _G["U"], _G["S"], _ = precompute.setup(cfg)
def one(a):
    L, n, w = a; cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    rows = decision_mask(P, "1d")
    W = buffered_targets(taker_imbalance(P, L), U, np.isfinite(P.f["close"]), n, rows, width=w)
    k0 = int(np.searchsorted(P.b, to_ms("2022-01-01")))
    eng = run(P, W, k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
    d = daily(eng, P, rows); d = d[(d.index >= to_ms("2022-01-01") // DAY_MS) & (d.index < to_ms("2023-01-01") // DAY_MS)]
    m, ci = boot_mean_ci(d.net, 5000, 20261212)
    return dict(L=L, n=n, 寬度=w, 年化2022=m * 365, 下界=ci[0] * 365, 上界=ci[1] * 365, 結論=verdict3(m, ci))
if __name__ == "__main__":
    out = Path("output/第十批_2022驗參數"); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    grid = list(itertools.product([1, 2, 3, 5, 7], [10, 15, 20, 30], [1.5, 2.0, 3.0]))
    with Pool(4, initializer=_init, initargs=(cfg,)) as p: g = pd.DataFrame(p.map(one, grid, chunksize=1))
    g9 = pd.read_csv("output/第九批_穩健度/穩健度格點.csv")[["L", "n", "寬度", "年化"]]
    m = g.merge(g9, on=["L", "n", "寬度"]); m.to_csv(out / "2022格點.csv", index=False)
    rho = float(m[["年化", "年化2022"]].rank().corr().iloc[0, 1])
    f = m[(m.L == 3) & (m.n == 20) & (m.寬度 == 2.0)].iloc[0]; c = m[(m.L == 7) & (m.n == 10) & (m.寬度 == 2.0)].iloc[0]
    s = {"正式組2022": float(f.年化2022), "挑戰組2022": float(c.年化2022), "挑戰組加入追蹤": bool(c.年化2022 > 0 and c.年化2022 > f.年化2022),
         "等級相關": rho, "2022為正比例": float((m.年化2022 > 0).mean()), "2022中位": float(m.年化2022.median()),
         "依L": m.groupby("L").年化2022.median().to_dict(), "依n": m.groupby("n").年化2022.median().to_dict()}
    (out / "摘要.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float)); print(json.dumps(s, ensure_ascii=False, indent=1, default=float))
