"""第三十一批：首次 USDC 永續（事前登記_第三十一批_USDC合約首上.md）。用法：python run_batch31.py [holdout]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
from run_batch14 import trade, first_midnight_at_or_after
import shadow_events as se
HOLDS = [7, 14, 30]
CACHE = ROOT / "output/第三十一批_USDC合約首上/_USDC首日.json"


def usdc_first():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    syms = [s for s in se.prefixes("data/futures/um/daily/klines/") if s.endswith("USDC")]
    out = {}
    for s in syms:
        out[s] = se.first_file_date("futures/um", s)
    CACHE.parent.mkdir(parents=True, exist_ok=True); CACHE.write_text(json.dumps(out))
    return out


def main(holdout=False):
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    P = load(cfg)
    U, _, _ = monthly_universe(P, month_starts("2021-07-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
    uf = usdc_first(); um = json.loads((ROOT / "影子盤/事件型/_快取/首日.json").read_text())["um"]
    si = {s: j for j, s in enumerate(P.syms)}; close = P.f["close"]; ev = []
    for s, d in uf.items():
        t = s[:-4] + "USDT"
        if not d or t not in si or not um.get(t):
            continue
        if se.d2ms(um[t]) > se.d2ms(d) - 30 * DAY_MS:
            continue
        k0 = first_midnight_at_or_after(P, se.d2ms(d) + DAY_MS)
        if k0 < P.T and np.isfinite(close[k0, si[t]]):
            ev.append((si[t], k0))
    lo, hi = (to_ms("2021-07-01"), to_ms("2023-01-01")) if holdout else (to_ms("2023-01-01"), to_ms("2026-12-01"))
    f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
    recs, daily = [], {}
    for j, k0 in ev:
        if not (lo <= P.b[k0] < hi) or P.b[k0] + 30 * DAY_MS >= hi or not U[k0, j]:
            continue
        res = [trade(P, U, j, k0, H, -1) for H in HOLDS]
        if any(r is None for r in res):
            continue
        recs.append({"sym": P.syms[j], "day": int(P.b[k0] // DAY_MS), **{f"H{H}": r[0] for H, r in zip(HOLDS, res)},
                     "平均": float(np.mean([r[0] for r in res]))})
        for r in res:
            for dd, v in r[1].items():
                daily[dd] = daily.get(dd, 0.0) + v / 10 / 3
    out = {"USDC合約總數": len(uf), "候選事件": len(ev), "事件數": len(recs)}
    if len(recs) >= 3:
        df = pd.DataFrame(recs)
        m, ci = boot_mean_ci(pd.Series(df["平均"].values, index=df["day"].values), 5000, 20261212)
        out.update({"每筆平均淨報酬": m, "95%區間": ci, "結論": verdict3(m, ci), "中位": float(df["平均"].median()), "勝率": float((df["平均"] > 0).mean()),
                    "各H平均": {f"H{H}": float(df[f"H{H}"].mean()) for H in HOLDS},
                    "逐年": df.groupby(pd.to_datetime(df.day * DAY_MS, unit="ms").dt.year)["平均"].agg(["mean", "count"]).to_dict()})
        if not holdout:
            ds = pd.Series(daily).sort_index(); x = pd.concat([ds, f07], axis=1).fillna(0.0); x = x[(x.index >= lo // DAY_MS) & (x.index < hi // DAY_MS)]
            out["和F07相關"] = float(x.iloc[:, 0].corr(x.iloc[:, 1]))
        od = CACHE.parent; df.to_csv(od / ("事件明細_保留考.csv" if holdout else "事件明細.csv"), index=False)
    (CACHE.parent / ("結果_保留考.json" if holdout else "結果.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "holdout")
