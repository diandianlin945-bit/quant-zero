"""第十九批：N02、R03 用 2021-07～2021-12 再考，並合併 2021-07～2022-12。"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import to_ms, DAY_MS
from af.candidates import load_candidates
from af.runner import run_candidate
from af import precompute
from af.replay import boot_mean_ci, verdict3
_G = {}
def _init(cfg):
    os.environ["OMP_NUM_THREADS"] = "1"; _G["cfg"] = cfg; _G["P"], _G["U"], _G["S"], _ = precompute.setup(cfg)
def _work(c):
    cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    k0 = int(np.searchsorted(P.b, to_ms("2021-07-01")))
    d, _ = run_candidate(P, c, U, S, k0, P.T, 1e6, cfg["costs"]["fee"])
    return c.cid, c.family, d.net[(d.index >= to_ms("2021-07-01") // DAY_MS) & (d.index < to_ms("2023-01-01") // DAY_MS)]
if __name__ == "__main__":
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    cands = [c for f, ids in (("families_batch11.yaml", ["N02_churn"]), ("families_batch13.yaml", ["R03_chain_fees"]))
             for c in load_candidates(ROOT / "設定" / f)[0] if c.family in ids]
    with Pool(4, initializer=_init, initargs=(cfg,)) as p:
        res = p.map(_work, cands, chunksize=1)
    out = {}
    for fam in ("N02_churn", "R03_chain_fees"):
        s = pd.concat([x for c, f, x in res if f == fam], axis=1).mean(axis=1)
        o = {}
        for nm, a, b in (("2021下半年", "2021-07-01", "2022-01-01"), ("2022", "2022-01-01", "2023-01-01"), ("合併", "2021-07-01", "2023-01-01")):
            x = s[(s.index >= to_ms(a) // DAY_MS) & (s.index < to_ms(b) // DAY_MS)].dropna()
            m, ci = boot_mean_ci(x, 5000, 20261212)
            o[nm] = {"年化": m * 365, "區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci), "有效天數": int((x != 0).sum())}
        out[fam] = o
    od = ROOT / "output/第十九批_2021再考"; od.mkdir(parents=True, exist_ok=True)
    (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
