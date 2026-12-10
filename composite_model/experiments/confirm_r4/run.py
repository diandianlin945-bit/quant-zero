"""用法（在 composite_model/ 底下）：
  python -m experiments.confirm_r4.run main      # 防偷看檢查 → 四個檢定（2022 ～ 2024）→ 參考項目
期末考（2025-01-08 起）全程上鎖，本程式沒有解鎖指令；資料只讀到 2024-12-31。"""
from cm.experiment import single_thread
single_thread()

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cm.access import DataAccess
from cm.experiment import Run, load_config, versions
from cm.ledger import Ledger
from cm.timeutil import fmt, to_ms
from experiments.confirm_r4 import core as C
from experiments.sensor_r3.features import quintile

HERE = Path(__file__).resolve().parent
CFG = HERE / "config.yaml"
OUT = HERE / "output"
_G = {}


def open_data(cfg, **kw):
    hold = to_ms(cfg["holdout_start"])
    end = to_ms(cfg["data_end"]) + 1
    assert end <= hold
    acc = DataAccess(cfg["spec_id"], hold, data_end_ms=end)
    D = C.Data(acc, cfg, **kw)
    for s, (k, m) in D.tabs.items():
        assert len(k) == 0 or k["event_time_ms"].max() < end, s
        assert len(m) == 0 or m["event_time_ms"].max() < end, s
    assert D.close_ms[-1] < end and not acc.unlocked
    return acc, D


def _trunc_one(a):
    s, t = a
    D = _G["D"]
    k, m = D.tabs[s]
    part = C.coin_features(C.as_of(k, t), C.as_of(m, t), D.cfg["features"])
    i, j = int(np.searchsorted(D.idx, t)), D.ci[s]
    bad = []
    for c in ("raw_T", "p_T", "raw_L", "p_L"):
        x = D.X[c][i, j]
        y = float(part[c].loc[t]) if t in part.index else np.nan
        if not (x == y or (np.isnan(x) and np.isnan(y))):
            bad.append(c)
    return s, int(t), bad


def truncation(D, n, seed):
    """截斷測試：兩個特徵各抽 n 個（幣, 時點）——只抽 BTC 以外的幣——把該幣每張輸入表砍到「該時點已可得」再重算，必須與全量計算完全相同。"""
    rng = np.random.default_rng(seed)
    out = {}
    _G["D"] = D
    for f in C.FEATS:
        X = D.X[f"raw_{f}"]
        cand = [s for s in D.coins if s != "BTCUSDT" and np.isfinite(X[:, D.ci[s]]).any()]
        pick = []
        for _ in range(n):
            s = cand[int(rng.integers(len(cand)))]
            r = np.flatnonzero(np.isfinite(X[:, D.ci[s]]))
            pick.append((s, int(D.idx[r[int(rng.integers(len(r)))]])))
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(_trunc_one, pick, chunksize=5))
        bad = [(s, t, b) for s, t, b in res if b]
        out[f] = {"n_tested": len(pick), "n_coins": len({s for s, _ in pick}), "n_mismatch": len(bad), "pass": len(bad) == 0,
                  "with_percentile": int(sum(np.isfinite(D.X[f"p_{f}"][int(np.searchsorted(D.idx, t)), D.ci[s]]) for s, t in pick)),
                  "examples": [{"coin": s, "t": fmt(t), "columns": b} for s, t, b in bad[:5]]}
    out["pass"] = all(out[f]["pass"] for f in C.FEATS)
    return out


def shuffle_runs(D, n, seed, lim):
    rows = []
    for i in range(n):
        Y = C.shuffled_Y(D, seed + 500 + i)
        r, summ = C.four_tests(D, "ret24", Y=Y, per_coin=False)
        rows.append({"p": [x.get("p") for x in r], "n_bh_significant": summ["n_bh_significant"], "n_confirmed": summ["n_confirmed"], "family_size": summ["family_size"]})
    any_sig = sum(x["n_bh_significant"] > 0 for x in rows)
    ps = [p for x in rows for p in x["p"] if p is not None]
    return {"runs": rows, "n_runs": n, "runs_with_any_bh_significant": int(any_sig), "runs_with_any_confirmed": int(sum(x["n_confirmed"] > 0 for x in rows)),
            "total_tests": len(ps), "total_raw_p_below_0.05": int(sum(p < 0.05 for p in ps)), "flag_if_runs_with_any_at_least": lim, "pass": bool(any_sig < lim)}


def main(stage="main"):
    cfg = load_config(CFG)
    acc, D = open_data(cfg)
    run = Run(CFG, OUT / stage)
    run.log(f"資料到 {fmt(D.close_ms[-1])}；期末考未解鎖（本規格已讀 {acc.reads_so_far()} 次）；幣數 {len(D.coins)}（固定名單 {len(D.fixed)}）")
    lc = cfg["leakcheck"]
    leak = {"truncation": truncation(D, lc["n_truncation_points"], cfg["seed"])}
    run.log(f"截斷測試：T 不一致 {leak['truncation']['T']['n_mismatch']}、L 不一致 {leak['truncation']['L']['n_mismatch']}（各 {lc['n_truncation_points']} 個）")
    if not leak["truncation"]["pass"]:
        run.save_json("防偷看檢查.json", leak)
        sys.exit("截斷測試未通過：停下來回報，不計算任何結果。")
    leak["shuffle"] = shuffle_runs(D, lc["n_shuffles"], cfg["seed"], lc["flag_if_runs_with_any_at_least"])
    run.log(f"打亂測試：{lc['n_shuffles']} 次中，至少一個校正後顯著的有 {leak['shuffle']['runs_with_any_bh_significant']} 次")
    run.save_json("防偷看檢查.json", leak)
    if not leak["shuffle"]["pass"]:
        sys.exit("打亂測試未通過：停下來回報，不計算任何結果。")
    rows, summ = C.four_tests(D, "ret24")
    ref72, summ72 = C.four_tests(D, "ret72")
    Qs = {s: quintile(D.spot[s]) if s in D.spot else np.full(len(D.idx), -1) for s in D.fixed}
    spot = {t: C.test_A(D, "T", t, Q=Qs, seed_off=11 + i) for i, t in enumerate(("ret24", "ret72"))}
    tr = {"T_long_high": C.trade(D, "T", +1), "L_short_high": C.trade(D, "L", -1), "T_short_high": C.trade(D, "T", -1), "L_long_high": C.trade(D, "L", +1)}
    led = Ledger(HERE / "試驗次數帳本.json")
    for r in rows:
        led.record(f"{r['test']}|{r['feature']}|ret24", "main", "主要：四個檢定之一")
    for r in ref72:
        led.record(f"{r['test']}|{r['feature']}|ret72", "reference", "參考：接下來 72 小時報酬")
    for t in spot:
        led.record(f"A|T 現貨版|{t}", "reference", "參考：T 的現貨版本")
    for k in tr:
        led.record(f"粗估|{k}", "reference", "參考：確認乙的可交易性粗估")
    res = {"stage": stage, "fixed": D.fixed, "n_coins": len(D.coins), "main": rows, "summary": summ, "ret72": ref72, "summary_ret72": summ72,
           "spot_T": spot, "spot_coins": sorted(D.spot), "trade": tr, "leakcheck": leak, "ledger": led.count(), "no_table": D.no_table,
           "holdout_reads": acc.reads_so_far(), "data_end": fmt(D.close_ms[-1]), "versions": versions()}
    run.save_json("結果.json", res)
    print("完成；確認", summ["n_confirmed"], "個（作裁定的檢定", summ["family_size"], "個）")


if __name__ == "__main__":
    main(*sys.argv[1:2])
