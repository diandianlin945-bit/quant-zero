"""第三批（掛單失衡近端／遠端、現貨成交佔比）家族層級檢定，照 事前登記_第三批.md。
用法：python run_batch3.py 輸出資料夾
- 每個變體：2023-01-01 起跑完整模擬（同一模擬器、同成本、100 萬 U 名目），存每日報酬；
  截斷、打亂兩項只用 2023-01-01～2023-06-30（掛單資料 2023 才有）；延遲測試用全期。
- 主判定：每個家族 12 個變體的平均每日淨報酬，2023-01-01～2026-11-30，週區塊重抽 5,000 次，三種結論；另報成本加倍。"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from af.data import to_ms, DAY_MS
from af.candidates import load_candidates
from af.runner import run_candidate, score_of
from af import precompute, checks
from af.replay import boot_mean_ci, verdict3

FAM_FILE = ROOT / "設定" / os.environ.get("AF_FAMILIES", "families_batch3.yaml")   # 第四批：AF_FAMILIES=families_batch4.yaml
START, CHK_END, END = "2023-01-01", "2023-07-01", "2026-12-01"
_G = {}


def _init(cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G["cfg"] = cfg
    _G["P"], _G["U"], _G["S"], _ = precompute.setup(cfg)


def _work(args):
    cand, out_dir, do_trunc = args
    cfg, P, U, S = _G["cfg"], _G["P"], _G["U"], _G["S"]
    fee, cap = cfg["costs"]["fee"], cfg["simulator"]["candidate_capital"]
    k0 = int(np.searchsorted(P.b, to_ms(START)))
    kchk = int(np.searchsorted(P.b, to_ms(CHK_END)))
    sc = score_of(P, cand)
    d0, e0 = run_candidate(P, cand, U, S, k0, P.T, cap, fee, score=sc)
    d1, _ = run_candidate(P, cand, U, S, k0, P.T, cap, fee, price_field="open1", score=sc)
    df = d0.join(d1[["net"]].rename(columns={"net": "net_delayed"}), how="left")
    df = df[(df.index >= to_ms(START) // DAY_MS) & (df.index < to_ms(END) // DAY_MS)]
    df.to_parquet(Path(out_dir) / f"{cand.cid.replace('|', '__')}.parquet")
    res = {"cid": cand.cid, "n_fills": len(e0.fills), "n_rejected": len(e0.rejected)}
    if do_trunc:
        res["truncation"] = checks.truncation_test(P, cand, to_ms(CHK_END), n=cfg["checks"]["truncation_points"], full=sc)
    res["shuffle"] = checks.shuffle_test(P, cand, U, S, k0, kchk, cap, fee, runs=cfg["checks"]["shuffle_runs"])
    res["delay"] = checks.delay_verdict(df.net, df.net_delayed, 0)
    # 覆蓋率：決定時點中，宇宙內有分數的幣數（中位數）
    rows = np.where(((P.b % DAY_MS) == 16 * 3_600_000) & (P.b >= to_ms(START)))[0]
    res["coverage_median"] = float(np.median([(U[k] & np.isfinite(sc[k])).sum() for k in rows]))
    res["universe_median"] = float(np.median([U[k].sum() for k in rows]))
    return res


def main(out_root):
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    out_root = Path(out_root); d = out_root / "候選逐日"; d.mkdir(parents=True, exist_ok=True)
    cands, fams = load_candidates(FAM_FILE)
    import itertools
    assert len(cands) == sum(len(list(itertools.product(*f["grid"].values()))) for f in fams.values()), len(cands)
    seen, jobs = set(), []
    for c in cands:
        key = f"{c.fn}|L{c.L_days}"
        jobs.append((c, str(d), key not in seen)); seen.add(key)
    with Pool(4, initializer=_init, initargs=(cfg,)) as pool:
        results = pool.map(_work, jobs, chunksize=1)
    per = {r["cid"]: r for r in results}
    n, seed = cfg["replay"]["bootstrap_n"], cfg["replay"]["seed"]
    out = {"families": {}, "variants": {}}
    for c in cands:
        x = pd.read_parquet(d / f"{c.cid.replace('|', '__')}.parquet")
        r = per[c.cid]
        out["variants"][c.cid] = {"年化淨報酬": float(x.net.mean() * 365), "夏普": checks.sharpe_d(x.net),
                                  "年化成本加倍": float(x.net2.mean() * 365), "年化扣成本前": float(x.gross.mean() * 365),
                                  "年化資金費": float(x.funding.mean() * 365), "年化手續費+滑價": float((x.fee + x.slip).mean() * 365),
                                  "截斷": r.get("truncation", {}).get("pass"), "打亂": r["shuffle"]["pass"],
                                  "打亂平均夏普": r["shuffle"]["mean_sharpe"], "延遲": r["delay"]["pass"],
                                  "覆蓋幣數中位": r["coverage_median"], "宇宙幣數中位": r["universe_median"],
                                  "成交筆數": r["n_fills"], "下不了的單": r["n_rejected"]}
        if "truncation" in r:
            out["variants"][c.cid]["截斷細節"] = r["truncation"]
    for fid in fams:
        cs = [c for c in cands if c.family == fid]
        net = pd.concat([pd.read_parquet(d / f"{c.cid.replace('|', '__')}.parquet").net.rename(c.cid) for c in cs], axis=1)
        net2 = pd.concat([pd.read_parquet(d / f"{c.cid.replace('|', '__')}.parquet").net2.rename(c.cid) for c in cs], axis=1)
        fam = {}
        for name, tab in (("主判定_平均每日淨報酬", net), ("成本加倍", net2)):
            s = tab.mean(axis=1, skipna=True)
            m, ci = boot_mean_ci(s, n, seed)
            fam[name] = {"年化": m * 365, "95%區間年化": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci), "天數": int(s.notna().sum())}
        s = net.mean(axis=1)
        fam["家族平均夏普"] = checks.sharpe_d(s)
        fam["逐年年化"] = {str(y): float(g.mean() * 365) for y, g in s.groupby(pd.to_datetime(s.index * DAY_MS, unit="ms").year)}
        fam["變體年化>0個數"] = int(sum(out["variants"][c.cid]["年化淨報酬"] > 0 for c in cs))
        out["families"][fid] = fam
        print(fid, json.dumps(fam, ensure_ascii=False, default=float), flush=True)
    (out_root / "家族檢定結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float, sort_keys=True))
    print("完成", int(time.time() - t0), "秒")


if __name__ == "__main__":
    main(sys.argv[1])
