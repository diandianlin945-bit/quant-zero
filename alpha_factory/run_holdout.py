"""保留考：指定家族檔與家族 id，跑 2022-01-01～2022-12-31（同變體平均），並算練習期與 F07 緩衝帶（L3、每邊 20）的每日相關。
用法：AF_FAMILIES=families_batch11.yaml python run_holdout.py 輸出資料夾 家族id ..."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import to_ms, DAY_MS
from af.candidates import load_candidates, Candidate
from af.runner import run_candidate
from af import precompute
from af.replay import boot_mean_ci, verdict3
FAM_FILE = ROOT / "設定" / os.environ["AF_FAMILIES"]
_G = {}
F07 = Candidate("REF_F07|L3|1d_buf|n20", "REF_F07", "F07 參考", "", "", "1d_buf", "taker_imbalance", 3, 20, "參考", "", ())


def _init(cfg):
    os.environ["OMP_NUM_THREADS"] = "1"; _G["cfg"] = cfg; _G["P"], _G["U"], _G["S"], _ = precompute.setup(cfg)


def _work(a):
    cand, start, end = a
    cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    k0 = int(np.searchsorted(P.b, to_ms(start)))
    d, _ = run_candidate(P, cand, U, S, k0, P.T, cfg["simulator"]["candidate_capital"], cfg["costs"]["fee"])
    d = d[(d.index >= to_ms(start) // DAY_MS) & (d.index < to_ms(end) // DAY_MS)]
    return cand.cid, start, d.net


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); ids = sys.argv[2:]
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    cands, _ = load_candidates(FAM_FILE); cands = [c for c in cands if c.family in ids]
    jobs = [(c, "2022-01-01", "2023-01-01") for c in cands] + [(F07, "2023-01-01", "2026-12-01"), (F07, "2022-01-01", "2023-01-01")]
    with Pool(4, initializer=_init, initargs=(cfg,)) as p:
        res = p.map(_work, jobs, chunksize=1)
    R = {(c, s): x for c, s, x in res}
    prac = Path(os.environ.get("AF_PRACTICE_DIR", "")) / "候選逐日"
    f07p, f07h = R[(F07.cid, "2023-01-01")], R[(F07.cid, "2022-01-01")]
    summ = {}
    for fid in ids:
        cs = [c for c in cands if c.family == fid]
        h = pd.concat([R[(c.cid, "2022-01-01")].rename(c.cid) for c in cs], axis=1).mean(axis=1)
        m, ci = boot_mean_ci(h, 5000, 20261212)
        p_ = pd.concat([pd.read_parquet(prac / f"{c.cid.replace('|', '__')}.parquet").net.rename(c.cid) for c in cs], axis=1).mean(axis=1)
        summ[fid] = {"2022年化": m * 365, "2022區間": [ci[0] * 365, ci[1] * 365], "2022結論": verdict3(m, ci),
                     "練習期與F07相關": float(p_.corr(f07p)), "2022與F07相關": float(h.corr(f07h)),
                     "練習期_F07加入後_年化": float(((p_ + f07p) / 2).mean() * 365),
                     "變體2022": {c.cid: float(R[(c.cid, '2022-01-01')].mean() * 365) for c in cs}}
    summ["F07參考"] = {"練習期年化": float(f07p.mean() * 365), "2022年化": float(f07h.mean() * 365)}
    pd.DataFrame({"f07": f07p}).to_parquet(out / "F07_練習期逐日.parquet")
    (out / "保留考.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
