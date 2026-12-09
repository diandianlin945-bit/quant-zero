"""整條流程。三個階段：
  dev        只讀開發期資料：算狀態、固定「狀態→打法」對照表、做因果檢查。
  rehearsal  彩排：在開發期內切一段假的期末考，只為了確認評分程式能跑（不拿來調任何東西）。
  final      期末考：只能跑一次。沿用 dev 固定下來的對照表。
用法： python pipeline.py dev | rehearsal | final"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import config as C
from data import load
from features import build_features
from states import option1, walk_forward, eval_start
from backtest import base_positions, net_pnl, switch_position
from evaluate import (forward_targets, ruler_a, build_table, ruler_b, compare_sharpe,
                      durations, sharpe_table, OPPONENTS)

MAIN = {"opt1": ("rule", 4), "opt2": ("hmm", C.HMM_MAIN), "opt3": ("gmm", C.GMM_MAIN)}
SENS = {f"hmm{k}": ("hmm", k) for k in C.HMM_SENS} | {f"gmm{k}": ("gmm", k) for k in C.GMM_SENS}
ALL = MAIN | SENS


def _wf(args):
    cutoff, name, kind, k, start, end = args
    d = load(cutoff)
    _, z, _ = build_features(d)
    s, info = walk_forward(z, kind, k, pd.Timestamp(start), pd.Timestamp(end))
    return name, s, info


def compute_states(cutoff, end, workers=4):
    """回傳所有方法在 [共同起點, end] 的狀態。"""
    d = load(cutoff)
    _, z, _ = build_features(d)
    start = eval_start(z)
    out = {"opt1": option1(z).loc[start:end]}
    jobs = [(cutoff, n, kind, k, str(start), str(end)) for n, (kind, k) in ALL.items() if kind != "rule"]
    infos = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, s, info in ex.map(_wf, jobs):
            out[name], infos[name] = s, info
            print(f"  done {name}", flush=True)
    return pd.DataFrame(out), infos, start


def evaluate_split(d, sig, states, tables, dev0, dev1, test0, test1):
    """tables=None 時用 [dev0, dev1] 建立對照表；否則沿用傳入的對照表。"""
    base = base_positions(sig)
    net = pd.DataFrame({c: net_pnl(base[c], d) for c in base.columns})
    fwd = forward_targets(d, net)
    res = {"tables": {}, "table_detail": {}, "methods": {}}
    pnl = net.copy()
    for name in states.columns:
        s = states[name]
        if tables is None:
            tab, det = build_table(s, net, dev0, dev1)
            res["table_detail"][name] = det
        else:
            tab = tables[name]
        res["tables"][name] = tab
        pos = switch_position(s, tab, base)
        pnl[name] = net_pnl(pos, d)
    for name in states.columns:
        s = states[name]
        m = {"k": int(ALL[name][1]),
             "ruler_a": ruler_a(s, fwd, test0, test1),
             "ruler_a_7d_block": ruler_a(s, fwd, test0, test1, block_days=7),
             "ruler_b": ruler_b(pnl, name, test0, test1),
             "ruler_b_7d_block": ruler_b(pnl, name, test0, test1, block_days=7),
             "duration_test": durations(s, test0, test1),
             "duration_dev": durations(s, dev0, dev1)}
        m["duration_ok"] = bool(m["duration_test"]["median"] >= C.MIN_DURATION_MEDIAN)
        if name != "opt1":
            m["vs_opt1"] = compare_sharpe(pnl, name, "opt1", test0, test1)
        res["methods"][name] = m
    _, _, stats, n, nb = sharpe_table(pnl[OPPONENTS], test0, test1)
    res["opponents"] = stats
    res["window"] = {"dev": [str(dev0), str(dev1)], "test": [str(test0), str(test1)]}
    return res, pnl


def _prep(cutoff):
    d = load(cutoff)
    raw, z, sig = build_features(d)
    return d, raw, z, sig


def causality_check(states_full, cut="2022-12-31 23:00"):
    """把資料砍到 cut 再重算一次：cut 以前的狀態必須一模一樣（證明沒有偷看未來）。"""
    d = load(cut)
    _, z, _ = build_features(d)
    start = eval_start(z)
    out = {"opt1": bool((option1(z).loc[start:cut] == states_full["opt1"].loc[start:cut]).all())}
    for name in ("opt2", "opt3"):
        kind, k = ALL[name]
        s, _ = walk_forward(z, kind, k, start, pd.Timestamp(cut))
        out[name] = bool((s == states_full[name].loc[start:cut]).all())
    return out


def main(phase):
    t_begin = time.time()
    if phase in ("dev", "rehearsal"):
        out = C.OUT_DIR / "dev"
        out.mkdir(parents=True, exist_ok=True)
        d, raw, z, sig = _prep(C.DEV_DATA_CUTOFF)
        assert d.index.max() <= pd.Timestamp(C.DEV_DATA_CUTOFF)
        sp = out / "states_dev.csv.gz"
        if sp.exists():
            states = pd.read_csv(sp, index_col=0, parse_dates=True)
            start = states.index[0]
        else:
            states, infos, start = compute_states(C.DEV_DATA_CUTOFF, C.DEV_LAST_DECISION)
            states.to_csv(sp)
            json.dump(infos, open(out / "retrain_log_dev.json", "w"))
        dev0, dev1 = start, pd.Timestamp(C.DEV_LAST_DECISION)
        if phase == "dev":
            base = base_positions(sig)
            net = pd.DataFrame({c: net_pnl(base[c], d) for c in base.columns})
            tables, detail = {}, {}
            for name in states.columns:
                tables[name], detail[name] = build_table(states[name], net, dev0, dev1)
            fwd = forward_targets(d, net)
            summary = {
                "data": {"first": str(d.index[0]), "last": str(d.index[-1]), "rows": int(len(d)),
                         "missing_bars": d.attrs["n_missing_bars"], "funding_prints": d.attrs["n_funding"]},
                "eval_start": str(start), "dev_window": [str(dev0), str(dev1)],
                "tables": tables, "table_detail": detail,
                "duration_dev": {n: durations(states[n], dev0, dev1) for n in states.columns},
                "state_share_dev": {n: states[n].value_counts(normalize=True).sort_index().round(4).to_dict()
                                    for n in states.columns},
                "ruler_a_dev_reference": {n: ruler_a(states[n], fwd, dev0, dev1) for n in MAIN},
                "causality_check": causality_check(states),
            }
            json.dump(summary, open(out / "dev_summary.json", "w"), indent=1, ensure_ascii=False)
            json.dump({"eval_start": str(start), "tables": tables},
                      open(out / "lookup_tables_FROZEN.json", "w"), indent=1)
            print(json.dumps({k: summary[k] for k in ("data", "eval_start", "tables", "duration_dev",
                                                      "causality_check")}, indent=1, ensure_ascii=False))
        else:
            # 彩排：假開發期到 2023-06-30，假期末考 2023-07-01 ~ 2024-12-30
            r_dev1 = pd.Timestamp("2023-06-30 23:00")
            r_t0, r_t1 = pd.Timestamp("2023-07-01 00:00"), pd.Timestamp("2024-12-30 23:00")
            res, _ = evaluate_split(d, sig, states, None, dev0, r_dev1, r_t0, r_t1)
            rdir = C.OUT_DIR / "rehearsal"
            rdir.mkdir(exist_ok=True)
            json.dump(res, open(rdir / "rehearsal_results.json", "w"), indent=1, ensure_ascii=False)
            for n, m in res["methods"].items():
                print(n, "A:", m["ruler_a"]["pass"], "B:", m["ruler_b"]["pass"],
                      "sharpe", round(m["ruler_b"]["sharpe"], 2), "dur", m["duration_test"]["median"])
    elif phase == "final":
        out = C.OUT_DIR / "final"
        out.mkdir(parents=True, exist_ok=True)
        marker = out / "FINAL_RUN_LOG.txt"
        if (out / "final_results.json").exists():
            sys.exit("期末考已經跑過一次（結果檔已存在），不得重跑。")
        frozen = json.load(open(C.OUT_DIR / "dev" / "lookup_tables_FROZEN.json"))
        with open(marker, "a") as f:
            f.write(f"final run started {pd.Timestamp.now('UTC')}\n")
        d, raw, z, sig = _prep(None)
        states, infos, start = compute_states(None, C.TEST_LAST_DECISION)
        states.to_csv(out / "states_all.csv.gz")
        json.dump(infos, open(out / "retrain_log_all.json", "w"))
        assert str(start) == frozen["eval_start"]
        dev_states = pd.read_csv(C.OUT_DIR / "dev" / "states_dev.csv.gz", index_col=0, parse_dates=True)
        same = {n: float((states[n].loc[dev_states.index] == dev_states[n]).mean()) for n in states.columns}
        dev0, dev1 = start, pd.Timestamp(C.DEV_LAST_DECISION)
        t0, t1 = pd.Timestamp(C.TEST_FIRST_DECISION), pd.Timestamp(C.TEST_LAST_DECISION)
        res, pnl = evaluate_split(d, sig, states, frozen["tables"], dev0, dev1, t0, t1)
        res["dev_states_reproduced_share"] = same
        res["data"] = {"first": str(d.index[0]), "last": str(d.index[-1]), "rows": int(len(d)),
                       "missing_bars": d.attrs["n_missing_bars"], "funding_prints": d.attrs["n_funding"]}
        json.dump(res, open(out / "final_results.json", "w"), indent=1, ensure_ascii=False)
        pnl.loc[dev0:t1].to_csv(out / "pnl_hourly.csv.gz")
        with open(marker, "a") as f:
            f.write(f"final run finished {pd.Timestamp.now('UTC')}\n")
        print("dev states reproduced:", same)
    print(f"elapsed {time.time() - t_begin:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
