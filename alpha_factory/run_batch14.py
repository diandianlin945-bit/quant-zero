"""第十四批：事件型（事前登記_第十四批_事件型.md）。用法：python run_batch14.py [holdout]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS, BAR_MS
from af.universe import monthly_universe
from af.replay import boot_mean_ci, verdict3
C_COIN, C_BSK = 2 * (0.0005 + 0.0010), 2 * (0.0005 + 0.0002)
HOLDS = {"V01": [7, 14, 30], "V02": [7, 14, 30], "V03": [3, 7, 14]}


def first_midnight_at_or_after(P, t):
    k = int(np.searchsorted(P.b, t))
    while k < P.T and P.b[k] % DAY_MS != 0:
        k += 1
    return k


def events(P, d):
    ev = []
    close = P.f["close"]
    d1 = pd.read_parquet(d / "d1.parquet")
    first = d1.groupby("sym").open_time.min()
    qv1 = d1.sort_values("open_time").groupby("sym").quote_volume.first()
    for j, s in enumerate(P.syms):
        ok = np.where(np.isfinite(close[:, j]))[0]
        if not len(ok) or s not in first or first[s] < to_ms("2021-07-01"):
            continue
        t0 = P.b[ok[0]]
        if qv1.get(s, 0) >= 2e7:
            ev.append(("V01", j, first_midnight_at_or_after(P, t0 + DAY_MS), -1))
    sp = pd.read_parquet(d / "spot_d1.parquet").groupby("sym").open_time.min()
    for j, s in enumerate(P.syms):
        if s in sp and s in first and (sp[s] - first[s]) >= 3 * DAY_MS:
            ev.append(("V02", j, first_midnight_at_or_after(P, int(sp[s]) + DAY_MS), -1))
    fu = pd.read_parquet(d / "fund.parquet").sort_values(["sym", "calc_time"])
    fu["prev"] = fu.groupby("sym").funding_interval_hours.shift()
    sw = fu[(fu.prev == 8) & (fu.funding_interval_hours < 8)]
    si = {s: j for j, s in enumerate(P.syms)}
    for _, r in sw.iterrows():
        if r.sym not in si:
            continue
        g = fu[(fu.sym == r.sym) & (fu.calc_time > r.calc_time - DAY_MS) & (fu.calc_time <= r.calc_time)].funding_rate.sum()
        if g == 0:
            continue
        ev.append(("V03", si[r.sym], first_midnight_at_or_after(P, int(r.calc_time) + 1), -1 if g > 0 else 1))
    return ev


def trade(P, U, j, k0, H, side):
    """回傳 (淨報酬, 每日序列 dict, 是否提早出場)。side = −1 做空該幣＋做多籃子；+1 反之。"""
    o, c, f = P.f["open"], P.f["close"], P.f["fund"]
    k1 = k0 + H * 3
    if k0 >= P.T or not np.isfinite(o[k0, j]) or k1 >= P.T:
        return None
    seg = c[k0:k1, j]
    early = not np.isfinite(o[k1, j])
    px1 = o[k1, j] if not early else seg[np.isfinite(seg)][-1]
    rc = px1 / o[k0, j] - 1
    fc = np.nansum(f[k0:k1, j]) if not early else np.nansum(f[k0:k0 + np.where(np.isfinite(seg))[0][-1] + 1, j])
    bsk = np.where(U[k0] & np.isfinite(o[k0]) & np.isfinite(o[k1]))[0]
    bsk = bsk[bsk != j]
    rb = np.mean(o[k1, bsk] / o[k0, bsk] - 1)
    fb = np.mean(np.nansum(f[k0:k1, bsk], axis=0))
    coin = side * rc - side * fc
    basket = -side * rb + side * fb
    net = coin + basket - C_COIN - C_BSK
    # 每日序列（相關用）：用每天 00:00 開盤價逐日
    days = {}
    for i in range(H):
        a, b = k0 + 3 * i, k0 + 3 * (i + 1)
        if not (np.isfinite(o[a, j]) and np.isfinite(o[b, j])):
            break
        r = side * (o[b, j] / o[a, j] - 1) - side * np.nansum(f[a:b, j]) - side * np.mean(o[b, bsk] / o[a, bsk] - 1)
        days[int(P.b[a] // DAY_MS)] = r - ((C_COIN + C_BSK) if i == 0 else 0)
    return net, days, early


def main(holdout=False):
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    P = load(cfg)
    U, S, _ = monthly_universe(P, month_starts("2021-07-01", cfg["data"]["data_end"]), cfg["universe"], cfg["costs"]["slippage_tiers"])
    ev = events(P, ROOT / cfg["data"]["dir"])
    lo, hi = (to_ms("2022-01-01"), to_ms("2023-01-01")) if holdout else (to_ms("2023-01-01"), to_ms("2026-12-01"))
    out, rows = {}, []
    f07 = pd.read_parquet(ROOT / "output/第十一批_槓桿與交易結構/保留考/F07_練習期逐日.parquet").f07
    for fam in ("V01", "V02", "V03"):
        recs, daily = [], {}
        for (fm, j, k0, side) in ev:
            if fm != fam or k0 >= P.T or not (lo <= P.b[k0] < hi):
                continue
            res = [trade(P, U, j, k0, H, side) for H in HOLDS[fam]]
            if any(r is None for r in res) or P.b[k0] + max(HOLDS[fam]) * DAY_MS >= hi:
                continue
            nets = [r[0] for r in res]
            recs.append({"sym": P.syms[j], "day": int(P.b[k0] // DAY_MS), "side": side, **{f"H{H}": n for H, n in zip(HOLDS[fam], nets)},
                         "平均": float(np.mean(nets)), "提早出場": any(r[2] for r in res)})
            for H, r in zip(HOLDS[fam], res):
                for dd, v in r[1].items():
                    daily[dd] = daily.get(dd, 0.0) + v / 10 / len(HOLDS[fam])     # 每筆事件 1/10 資金、3 個 H 平均
        if not recs:
            out[fam] = {"事件數": 0}; continue
        df = pd.DataFrame(recs); rows.append(df.assign(fam=fam))
        s = pd.Series(df["平均"].values, index=df["day"].values)
        m, ci = boot_mean_ci(s, 5000, 20261212)
        ds = pd.Series(daily).sort_index()
        out[fam] = {"事件數": len(df), "每筆平均淨報酬": m, "95%區間": ci, "結論": verdict3(m, ci),
                    "各H平均": {f"H{H}": float(df[f"H{H}"].mean()) for H in HOLDS[fam]}, "勝率": float((df["平均"] > 0).mean()),
                    "提早出場筆數": int(df["提早出場"].sum()), "逐年": df.groupby(pd.to_datetime(df.day * DAY_MS, unit="ms").dt.year)["平均"].agg(["mean", "count"]).to_dict(),
                    "每日部位年化（每筆1/10資金）": float(ds.reindex(range(lo // DAY_MS, hi // DAY_MS)).fillna(0).mean() * 365)}
        if not holdout:
            x = pd.concat([ds, f07], axis=1).fillna(0.0)
            x = x[(x.index >= lo // DAY_MS) & (x.index < hi // DAY_MS)]
            out[fam]["和F07相關"] = float(x.iloc[:, 0].corr(x.iloc[:, 1]))
    od = ROOT / "output" / ("第十四批_事件型_2022" if holdout else "第十四批_事件型"); od.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.concat(rows).to_csv(od / "事件明細.csv", index=False)
    (od / "結果.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "holdout")
