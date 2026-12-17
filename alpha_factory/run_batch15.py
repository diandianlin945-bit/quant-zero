"""第十五批：事件型二（事前登記_第十五批_事件型二.md）。用法：python run_batch15.py [holdout]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
from run_batch14 import trade, first_midnight_at_or_after
HOLDS = [7, 14, 30]


def events(P, d):
    d1 = pd.read_parquet(d / "d1.parquet"); sp = pd.read_parquet(d / "spot_d1.parquet")
    pf = d1.groupby("sym").open_time.agg(["min", "max"]); sf = sp.groupby("sym").open_time.agg(["min", "max"])
    qv1 = d1.sort_values("open_time").groupby("sym").quote_volume.first()
    x = pf.join(sf, lsuffix="_p", rsuffix="_s", how="inner")
    si = {s: j for j, s in enumerate(P.syms)}
    close = P.f["close"]; ev = []
    for s, r in x.iterrows():
        if s not in si:
            continue
        j = si[s]
        if r.min_s <= r.min_p - 30 * DAY_MS and r.min_p >= to_ms("2021-07-01") and qv1.get(s, 0) >= 2e7:
            ok = np.where(np.isfinite(close[:, j]))[0]
            if len(ok):
                ev.append(("W01", j, first_midnight_at_or_after(P, P.b[ok[0]] + DAY_MS), -1))
        if r.max_s < r.max_p - 7 * DAY_MS and r.max_s < to_ms("2026-11-20"):
            ev.append(("W02", j, first_midnight_at_or_after(P, int(r.max_s) + 2 * DAY_MS), -1))   # 現貨最後一根收盤 = max_s+1 天，再滿 24 小時
    return ev


def main(holdout=False):
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    P = load(cfg)
    U, _, _ = monthly_universe(P, month_starts("2021-07-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
    ev = events(P, ROOT / "data")
    lo, hi = (to_ms("2021-07-01"), to_ms("2023-01-01")) if holdout else (to_ms("2023-01-01"), to_ms("2026-12-01"))
    f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
    out, rows = {}, []
    for fam in ("W01", "W02"):
        recs, daily = [], {}
        for fm, j, k0, side in ev:
            if fm != fam or k0 >= P.T or not (lo <= P.b[k0] < hi) or P.b[k0] + 30 * DAY_MS >= hi:
                continue
            res = [trade(P, U, j, k0, H, side) for H in HOLDS]
            if any(r is None for r in res):
                continue
            recs.append({"sym": P.syms[j], "day": int(P.b[k0] // DAY_MS), **{f"H{H}": r[0] for H, r in zip(HOLDS, res)},
                         "平均": float(np.mean([r[0] for r in res])), "提早出場": any(r[2] for r in res)})
            for r in res:
                for dd, v in r[1].items():
                    daily[dd] = daily.get(dd, 0.0) + v / 10 / 3
        if len(recs) < 3:
            out[fam] = {"事件數": len(recs)}; continue
        df = pd.DataFrame(recs); rows.append(df.assign(fam=fam))
        m, ci = boot_mean_ci(pd.Series(df["平均"].values, index=df["day"].values), 5000, 20261212)
        ds = pd.Series(daily).sort_index()
        out[fam] = {"事件數": len(df), "每筆平均淨報酬": m, "95%區間": ci, "結論": verdict3(m, ci), "中位": float(df["平均"].median()),
                    "各H平均": {f"H{H}": float(df[f"H{H}"].mean()) for H in HOLDS}, "勝率": float((df["平均"] > 0).mean()),
                    "提早出場筆數": int(df["提早出場"].sum()),
                    "逐年": df.groupby(pd.to_datetime(df.day * DAY_MS, unit="ms").dt.year)["平均"].agg(["mean", "count"]).to_dict()}
        if not holdout:
            x = pd.concat([ds, f07], axis=1).fillna(0.0); x = x[(x.index >= lo // DAY_MS) & (x.index < hi // DAY_MS)]
            out[fam]["和F07相關"] = float(x.iloc[:, 0].corr(x.iloc[:, 1]))
    od = ROOT / "output" / ("第十五批_事件型二_保留考" if holdout else "第十五批_事件型二"); od.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.concat(rows).to_csv(od / "事件明細.csv", index=False)
    (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "holdout")
