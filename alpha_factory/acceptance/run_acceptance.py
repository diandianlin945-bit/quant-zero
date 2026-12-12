"""第十四節六項驗收。用法（在 alpha_factory/ 底下）：python -m acceptance.run_acceptance
第 5 項（重播連跑兩次輸出相同）需要兩份完整重播輸出：output/重播_run1、output/重播_run2。"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from af.data import to_ms, fmt, BAR_MS, DAY_MS                         # noqa: E402
from af.precompute import setup                                        # noqa: E402
from af.universe import universe_at                                    # noqa: E402
from af.sim import Engine, run                                         # noqa: E402
from af.candidates import load_candidates, leaky_candidate, build_targets   # noqa: E402
from af.runner import score_of, run_candidate                          # noqa: E402
from af.shadow import ShadowRunner                                     # noqa: E402
from af import checks, replay as rp, ledger                            # noqa: E402

OUT = ROOT / "output/驗收"


def a1_buy_and_hold(P, cfg):
    """等權買進持有全宇宙一個月：模擬器 vs 獨立手算。"""
    s, e = to_ms("2024-06-01"), to_ms("2024-07-01")
    inu, slip, _ = universe_at(P, s, cfg["universe"], cfg["costs"]["slippage_tiers"])
    fee, cap = cfg["costs"]["fee"], 1_000_000.0
    ks, ke = int(np.searchsorted(P.b, s)), int(np.searchsorted(P.b, e))
    N = int(inu.sum())
    w = np.where(inu, 1.0 / N, 0.0)
    eng = Engine(cap, P.specs, fee, P.C)
    for k in range(ks, ke + 1):
        eng.step(k, P.f["open"][k], P.f["fund"][k - 1], w if k == ks else None, slip)
    sim_final = eng.E
    # ---- 手算（不呼叫模擬器）----
    o, fu = P.f["open"], P.f["fund"]
    lot, mq, mn = P.specs["lot"], P.specs["min_qty"], P.specs["min_notional"]
    total, rows = cap, []
    for j in np.where(inu)[0]:
        p0 = o[ks, j]
        q = np.trunc((cap / N / p0) / lot[j]) * lot[j]
        if abs(q) < mq[j] or q * p0 < mn[j]:
            rows.append((P.syms[j], 0.0, 0, 0, 0, 0, "沒成交"))
            continue
        buy_cost = q * p0 * (fee + slip[j])
        path = o[ks:ke + 1, j]
        fin = np.isfinite(path)
        last_i = int(np.where(fin)[0].max())
        px_end = path[last_i]
        funding = -sum(q * o[k, j] * fu[k - 1, j] for k in range(ks + 1, ks + last_i + 1) if np.isfinite(fu[k - 1, j]))
        exit_cost = q * px_end * (fee + slip[j]) if last_i < ke - ks else 0.0       # 中途下架才會強制平倉
        pnl = q * (px_end - p0) + funding - buy_cost - exit_cost
        total += pnl
        rows.append((P.syms[j], q, p0, px_end, funding, pnl, "持有到月底" if not exit_cost else "中途下架平倉"))
    diff = sim_final - total
    gross_ew = float(np.nanmean(o[ke][inu] / o[ks][inu] - 1))
    res = {"期間": "2024-06-01 ～ 2024-07-01", "宇宙幣數": N, "資金": cap, "模擬器期末淨值": sim_final, "手算期末淨值": total,
           "差額": diff, "通過": bool(abs(diff) < 1e-6 * cap),
           "參考：等權平均報酬（不含成本、不含資金費）": gross_ew, "模擬器報酬（含成本與資金費）": sim_final / cap - 1}
    pd.DataFrame(rows, columns=["幣", "數量", "進場價", "月底價", "資金費", "損益", "狀態"]).to_csv(OUT / "1_手算明細.csv", index=False)
    return res


def a2_backtest_vs_shadow(P, U, S, cfg, cands):
    s, e = to_ms("2024-03-01"), to_ms("2024-05-01")
    k0, k1 = int(np.searchsorted(P.b, s)), int(np.searchsorted(P.b, e))
    pick = [c for c in cands if c.cid in ("F01_short_reversal|L2|8h|n10", "F03_funding_carry|L3|1d|n20", "F08_low_vol|L14|7d|n10")]
    out = {}
    for c in pick:
        W, rows = build_targets(P, c, score_of(P, c), U)
        # 回測模式的分批持有：批次從 k0 前 H 天開始累積 —— 影子盤從同一點暖機
        e_bt = run(P, W, k0, k1, 1_000_000, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
        sr = ShadowRunner(P, c, cfg, 1_000_000)
        e_sh = sr.run(k0, k1, warm_from=0 if c.hold in ("3d", "7d") else None)
        same = e_bt.fills == e_sh.fills
        out[c.cid] = {"回測成交筆數": len(e_bt.fills), "影子盤成交筆數": len(e_sh.fills), "逐筆完全相同": bool(same),
                      "期末淨值（回測）": e_bt.E, "期末淨值（影子盤）": e_sh.E}
        if not same:
            first = next((i for i, (a, b) in enumerate(zip(e_bt.fills, e_sh.fills)) if a != b), None)
            out[c.cid]["第一筆不同"] = [str(e_bt.fills[first]) if first is not None else None, str(e_sh.fills[first]) if first is not None else None]
    return {"期間": "2024-03-01 ～ 2024-05-01", "候選": out, "通過": all(v["逐筆完全相同"] for v in out.values())}


def a3_min_notional(P, U, S, cfg, cands):
    c = next(x for x in cands if x.cid == "F02_mid_momentum|L14|1d|n20")
    s, e = to_ms("2024-01-01"), to_ms("2024-04-01")
    k0, k1 = int(np.searchsorted(P.b, s)), int(np.searchsorted(P.b, e))
    W, rows = build_targets(P, c, score_of(P, c), U)
    res = {}
    for cap in (1_000_000, 10_000, 1_500, 300):
        eng = run(P, W, k0, k1, cap, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
        want = len(eng.fills) + len(eng.rejected)
        reasons = pd.Series([r[4] for r in eng.rejected]).value_counts().to_dict()
        res[f"{cap:,} U"] = {"想下的單": want, "成交": len(eng.fills), "下不了的單": len(eng.rejected),
                             "下不了的比例": round(len(eng.rejected) / max(want, 1), 4), "原因": reasons}
    vals = [res[k]["下不了的比例"] for k in res]
    return {"候選": c.cid, "期間": "2024-01-01 ～ 2024-04-01", "各資金規模": res,
            "通過": bool(vals[-1] > vals[0] and res["300 U"]["下不了的單"] > 0)}


def a4_leak(P, U, S, cfg, run_dir):
    lk = leaky_candidate()
    js = json.loads((run_dir / "檢查結果.json").read_text())
    tr = js["truncation"][f"{lk.fn}|L{lk.L_days}"]
    sh = js["candidates"][lk.cid]["shuffle"]
    sr = pd.read_parquet(run_dir / "候選逐日" / f"{lk.cid.replace('|', '__')}.parquet")
    chk = {lk.cid: {"truncation": tr["pass"], "shuffle": sh["pass"]}}
    day_s = to_ms("2024-01-01") // DAY_MS
    ev = rp.evaluate(sr, day_s, 90, chk[lk.cid], 0)
    chosen, _ = rp.select({lk.cid: sr}, [lk], day_s, 90, chk, cfg["selection"], 0)
    return {"假候選": lk.cid, "回看窗 90 天的扣成本夏普（假的，因為偷看）": ev.get("sharpe"),
            "截斷測試": {"測試點": tr["n_tested"], "不一致": tr["n_mismatch"], "通過": tr["pass"]},
            "打亂測試": {"平均夏普": sh["mean_sharpe"], "通過": sh["pass"]},
            "延遲測試": ev.get("delay"), "被擋下的原因": ev.get("why"), "是否入選": bool(chosen),
            "通過": (not chosen) and (not tr["pass"])}


def a5_repeat(run1, run2):
    f1 = json.loads((run1 / "輸出指紋.json").read_text())
    f2 = json.loads((run2 / "輸出指紋.json").read_text())
    diff = sorted(k for k in set(f1) | set(f2) if f1.get(k) != f2.get(k))
    return {"檔案數": len(f1), "不同的檔案": diff[:20], "通過": len(diff) == 0 and len(f1) > 0}


def a6_ledger(run_dir):
    js = json.loads((run_dir / "試驗次數帳本.json").read_text())
    return {"家族數": js["家族數"], "變體數": js["變體數"], "回看窗種數": js["回看窗種數"], "回看窗": js["回看窗"],
            "變體 × 回看窗": js["工廠層級設定組合數（變體 × 回看窗）"], "各家族變體數": js["各家族變體數"],
            "通過": js["家族數"] == 12 and js["變體數"] > 0 and js["回看窗種數"] == 3}


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text())
    P, U, S, _ = setup(cfg)
    cands, _ = load_candidates()
    run1, run2 = ROOT / "output/重播_run1", ROOT / "output/重播_run2"
    res = {}
    steps = {"1": lambda: a1_buy_and_hold(P, cfg), "2": lambda: a2_backtest_vs_shadow(P, U, S, cfg, cands),
             "3": lambda: a3_min_notional(P, U, S, cfg, cands), "4": lambda: a4_leak(P, U, S, cfg, run1),
             "5": lambda: a5_repeat(run1, run2), "6": lambda: a6_ledger(run1)}
    prev = OUT / "驗收結果.json"
    if prev.exists():
        res = json.loads(prev.read_text())
    for k, f in steps.items():
        if only and k not in only:
            continue
        res[k] = f()
        print(k, "通過" if res[k]["通過"] else "未通過", flush=True)
        prev.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    main(sys.argv[1:] or None)
