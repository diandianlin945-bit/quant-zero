"""第一段：每個候選跑一次完整歷史（只用過去資料的訊號 + 同一個模擬器），存下
- 每日報酬（原版）、每日報酬（成交延後 1 小時，延遲測試用）
- 截斷測試、打亂測試（只用 2023-01-01 以前的資料）
月度選拔只從這些結果裡「切出回看窗」來用，所以第 m 個月的選拔只看得到 m 之前的報酬。"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from af.data import load, month_starts, to_ms, ROOT
from af.universe import monthly_universe
from af.candidates import load_candidates, leaky_candidate
from af.runner import run_candidate, score_of
from af import checks

_G = {}


def setup(cfg):
    P = load(cfg)
    months = month_starts("2021-07-01", cfg["data"]["data_end"])
    U, S, _ = monthly_universe(P, months, cfg["universe"], cfg["costs"]["slippage_tiers"])
    syms = [s for s, e in zip(P.syms, U.any(axis=0)) if e]
    P = load(cfg, syms)
    U, S, info = monthly_universe(P, months, cfg["universe"], cfg["costs"]["slippage_tiers"])
    return P, U, S, info


def _init(cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G["cfg"] = cfg
    _G["P"], _G["U"], _G["S"], _ = setup(cfg)


def _work(args):
    cand, out_dir, trunc_done = args
    cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    fee = cfg["costs"]["fee"]
    cap = cfg["simulator"]["candidate_capital"]
    k0 = int(np.searchsorted(P.b, to_ms("2022-01-01")))
    pre = to_ms(cfg["checks"]["pre_replay_end"])
    kpre = int(np.searchsorted(P.b, pre))
    sc = score_of(P, cand)
    d0, e0 = run_candidate(P, cand, U, S, k0, P.T, cap, fee, score=sc)
    d1, _ = run_candidate(P, cand, U, S, k0, P.T, cap, fee, price_field="open1", score=sc)
    df = d0.join(d1[["net"]].rename(columns={"net": "net_delayed"}), how="left")
    safe = cand.cid.replace("|", "__")
    df.to_parquet(Path(out_dir) / f"{safe}.parquet")
    res = {"cid": cand.cid, "n_fills": len(e0.fills), "n_rejected": len(e0.rejected)}
    key = f"{cand.fn}|L{cand.L_days}"
    if key not in trunc_done:
        res["truncation"] = (key, checks.truncation_test(P, cand, pre, n=cfg["checks"]["truncation_points"], full=sc))
    res["shuffle"] = checks.shuffle_test(P, cand, U, S, k0, kpre, cap, fee, runs=cfg["checks"]["shuffle_runs"])
    return res


def main(out_root, cfg, procs=4, include_leak=True):
    out_dir = Path(out_root) / "候選逐日"
    out_dir.mkdir(parents=True, exist_ok=True)
    cands, _ = load_candidates()
    if include_leak:
        cands = cands + [leaky_candidate()]
    seen, jobs = set(), []
    for c in cands:                       # 截斷測試只依「計算式 + 回看長度」而定：同一組只測一次
        key = f"{c.fn}|L{c.L_days}"
        jobs.append((c, str(out_dir), set() if key not in seen else {key}))
        seen.add(key)
    with Pool(procs, initializer=_init, initargs=(cfg,)) as pool:
        results = pool.map(_work, jobs, chunksize=1)
    trunc = {}
    for r in results:
        if "truncation" in r:
            k, v = r.pop("truncation")
            trunc[k] = v
    out = {"truncation": dict(sorted(trunc.items())), "candidates": {r["cid"]: r for r in results}}
    (Path(out_root) / "檢查結果.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True))
    return out
