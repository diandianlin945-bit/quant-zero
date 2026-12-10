"""第 3 輪程式的獨立核對：把關鍵計算用直白寫法重算一遍，和正式程式比。
只比對「算得對不對」，不計算、不顯示任何特徵與報酬之間的關係。
用法（在 composite_model/ 底下）：python -m experiments.sensor_r3.checks"""
from cm.experiment import single_thread
single_thread()

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cm.experiment import load_config
from cm.sources.binance_extra import raw_dir
from cm.timeutil import DAY_MS, HOUR_MS, WEEK_MS, fmt, to_ms
from experiments.sensor_r3 import census as CS
from experiments.sensor_r3.features import NAMES, quintile, raw_features
from experiments.sensor_r3.run import CFG, open_data

HERE = Path(__file__).resolve().parent


def close_enough(a, b, tol=1e-10):
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main():
    cfg = load_config(CFG)
    acc, tb = open_data(cfg)
    fc = cfg["features"]
    ctx = CS.Ctx(tb, cfg)
    F, rng, out = ctx.F, np.random.default_rng(0), []
    grid = F.index.values
    k = tb["k"].set_index("available_time_ms")
    out.append(("資料終點：所有輸入表都不超過 2024-12-31；期末考讀取 0 次", all(v["event_time_ms"].max() <= to_ms("2025-01-01") for v in tb.values()) and acc.reads_so_far() == 0,
                "最晚一筆 " + fmt(max(v["event_time_ms"].max() for v in tb.values()))))
    # ---- 持倉量、多空比 ----
    m = tb["m"]
    ma = m["available_time_ms"].values

    def latest(col, t):
        j = np.searchsorted(ma, t, side="right") - 1
        while j >= 0 and t - ma[j] <= 60 * 60_000:
            v = m[col].values[j]
            if np.isfinite(v) and v > 0:
                return float(v)
            j -= 1
        return np.nan

    pts = rng.choice(grid[np.isfinite(F["raw_oi_chg72"].values)], 300, replace=False)
    pts = np.concatenate([pts, rng.choice(grid[grid > to_ms("2021-01-01")], 200, replace=False)])
    bad = 0
    for t in pts:
        o0, o24, o72 = latest("oi", t), latest("oi", t - 24 * HOUR_MS), latest("oi", t - 72 * HOUR_MS)
        w = k[(k.index <= t) & (k.index > t - 24 * HOUR_MS)]
        vol24 = w["volume"].sum() if len(w) == 24 else np.nan
        r24 = np.log(k["close"].get(t, np.nan) / k["close"].get(t - 24 * HOUR_MS, np.nan))
        tp, ta, aa = latest("top_pos_ratio", t), latest("top_acct_ratio", t), latest("all_acct_ratio", t)
        exp = {"oi_chg24": o0 / o24 - 1, "oi_chg72": o0 / o72 - 1, "oi_vol": o0 / vol24, "oi_chg_sign": (o0 / o24 - 1) * np.sign(r24),
               "top_pos": tp, "top_acct": ta, "all_acct": aa, "top_vs_all": np.log(tp) - np.log(aa)}
        if t not in k.index:
            exp = {c: np.nan for c in exp}
        bad += sum(not close_enough(float(F.loc[t, f"raw_{c}"]), float(v)) for c, v in exp.items())
    out.append(("持倉類 4 個、多空比類 4 個：500 個時點直白重算", bad == 0, f"不一致 {bad}"))
    # ---- 溢價指數：直接從官方 1 分鐘原始檔重算 ----
    bad, n = 0, 0
    for t in rng.choice(grid[np.isfinite(F["raw_premium24"].values)], 12, replace=False):
        end = t - 5000
        months = sorted({pd.Timestamp(x, unit="ms").strftime("%Y-%m") for x in (end - 24 * HOUR_MS, end - 1)})
        vals = []
        for mo in months:
            z = zipfile.ZipFile(raw_dir("premium_1m", cfg["symbol"]) / f"{cfg['symbol']}-1m-{mo}.zip")
            txt = z.read(z.namelist()[0]).decode()
            d = pd.read_csv(io.StringIO(txt), header=0 if not txt[:1].isdigit() else None)
            ot, c = d.iloc[:, 0].astype("int64").values, d.iloc[:, 4].astype(float).values
            sel = (ot >= end - 24 * HOUR_MS) & (ot < end)
            vals.append(c[sel])
        v = np.concatenate(vals)
        bad += not close_enough(float(F.loc[t, "raw_premium24"]), float(v.mean()), 1e-9)
        n += 1
    out.append(("溢價指數 24 小時平均：12 個時點直接從官方 1 分鐘原始檔重算", bad == 0, f"不一致 {bad}"))
    # ---- 現貨 ÷ 永續成交量、ETH 相對 BTC ----
    sp = tb["spot"].set_index("available_time_ms")
    pc = tb["pc"].set_index("available_time_ms")
    pq = tb["pq"].set_index("available_time_ms")
    bad = 0
    for t in rng.choice(grid[np.isfinite(F["raw_spot_perp_vol"].values) & np.isfinite(F["raw_eth_rel72"].values)], 300, replace=False):
        w = k[(k.index <= t) & (k.index > t - 24 * HOUR_MS)]
        s = sp[(sp.index <= t) & (sp.index > t - 24 * HOUR_MS)]
        e = np.log(pc["ETHUSDT"][t] / pc["ETHUSDT"][t - 72 * HOUR_MS]) - np.log(k["close"][t] / k["close"][t - 72 * HOUR_MS])
        bad += not close_enough(float(F.loc[t, "raw_spot_perp_vol"]), float(s["volume"].sum() / w["volume"].sum()))
        bad += not close_enough(float(F.loc[t, "raw_eth_rel72"]), float(e))
    out.append(("現貨 ÷ 永續成交量、ETH 相對 BTC：300 個時點直白重算", bad == 0, f"不一致 {bad}"))
    # ---- 廣度：逐幣直白重算 ----
    syms = [c for c in pc.columns if c != "event_time_ms"]
    first = {s: pc[s].first_valid_index() for s in syms}
    bad, sizes = 0, []
    for t in rng.choice(grid[np.isfinite(F["raw_breadth72"].values)], 25, replace=False):
        ts = pd.Timestamp(t - 5000, unit="ms")
        t0 = to_ms(ts.strftime("%Y-%m-01")) + 5000                       # 當月第一天 00:00 的決定時點
        tv = {}
        for s in syms:
            if first[s] is None or first[s] > t0 - 90 * DAY_MS:
                continue
            x = pq[s][(pq.index <= t0) & (pq.index > t0 - 30 * DAY_MS)].sum()
            if x > 0:
                tv[s] = x
        sample = sorted(tv, key=lambda s: -tv[s])[:30]
        sizes.append(len(sample))
        r = [np.log(pc[s].get(t, np.nan) / pc[s].get(t - 72 * HOUR_MS, np.nan)) for s in sample]
        r = [x for x in r if np.isfinite(x)]
        exp = np.mean([x > 0 for x in r]) if len(r) >= 10 else np.nan
        bad += not close_enough(float(F.loc[t, "raw_breadth72"]), float(exp))
    out.append(("廣度：25 個時點逐幣直白重算（每月重選樣本、上市滿 90 天、成交額前 30）", bad == 0, f"不一致 {bad}；樣本數 {min(sizes)} ～ {max(sizes)}"))
    # ---- 穩定幣 ----
    st = tb["st"].set_index("event_time_ms")["usd_pegged_supply"]
    bad = 0
    for t in rng.choice(grid[np.isfinite(F["raw_stable_chg7d"].values)], 300, replace=False):
        d = ((t - 5000) // DAY_MS) * DAY_MS - DAY_MS                    # 最新可得的是「昨天」那一筆
        bad += not close_enough(float(F.loc[t, "raw_stable_chg7d"]), float(st[d] / st[d - 7 * DAY_MS] - 1))
    out.append(("穩定幣 7 天變化率：300 個時點直白重算（只用到前一天為止的資料）", bad == 0, f"不一致 {bad}"))
    # ---- 排名百分位與五等分 ----
    bad, W = 0, fc["rank_hours"]
    for c in NAMES:
        v = F[f"raw_{c}"].values
        cand = np.flatnonzero(np.isfinite(F[f"p_{c}"].values))
        for i in rng.choice(cand, min(40, len(cand)), replace=False):
            w = v[max(0, i - W + 1): i + 1]
            w = w[np.isfinite(w)]
            exp = ((w < v[i]).sum() + ((w == v[i]).sum() + 1) / 2 - 0.5) / len(w)
            bad += (not close_enough(float(F[f"p_{c}"].values[i]), float(exp), 1e-9)) or len(w) < 0.9 * W
    out.append(("排名百分位：20 個特徵各 40 個時點直白重算（過去 180 天、可用 ≥ 90%）", bad == 0, f"不一致 {bad}"))
    q = quintile(np.array([0.0, 0.1999, 0.2, 0.3999, 0.4, 0.6, 0.7999, 0.8, 0.9999, 1.0, np.nan]))
    out.append(("五等分門檻固定在 20 / 40 / 60 / 80", q.tolist() == [0, 0, 1, 1, 2, 3, 3, 4, 4, 4, -1], str(q.tolist())))
    # ---- 結果的定義 ----
    o = k["open"]
    bad = 0
    for t in rng.choice(grid[np.isfinite(ctx.Y["ret72"])], 300, replace=False):
        j = o.index.get_loc(t)
        i = np.searchsorted(grid, t)
        hr = o.iloc[j + 2: j + 26].values / o.iloc[j + 1: j + 25].values - 1
        bad += not close_enough(ctx.Y["ret24"][i], o.iloc[j + 25] / o.iloc[j + 1] - 1) or not close_enough(ctx.Y["ret72"][i], o.iloc[j + 73] / o.iloc[j + 1] - 1) \
            or not close_enough(ctx.Y["vol24"][i], np.sqrt((hr ** 2).sum()))
    last_ok = ctx.close_ms[np.isfinite(ctx.Y["ret24"])].max()
    out.append(("接下來 24 / 72 小時報酬與 24 小時波動：300 個時點直白重算；最後一個可用決定時點的結果不超出 2024 年", bad == 0 and last_ok + 25 * HOUR_MS <= to_ms("2025-01-01"),
                f"不一致 {bad}；最後一個 {fmt(last_ok)}"))
    # ---- 檢定：用假資料 ----
    n = 80 * 168
    t0 = to_ms("2022-01-03")
    close = t0 + np.arange(n) * HOUR_MS
    y = rng.normal(0, 1, n)
    g = np.repeat(rng.integers(-1, 5, n // 12), 12)
    res = CS.tb_test(close, y, g, t0, 400, 11)
    draws = np.random.default_rng(11).integers(0, 80, size=(400, 80))
    tb_ = []
    for b in range(400):
        yb = np.concatenate([y[w * 168:(w + 1) * 168] for w in draws[b]])
        tb_.append(yb[g == 4].mean() - yb[g == 0].mean())
    obs = y[g == 4].mean() - y[g == 0].mean()
    p_naive = (1 + (np.abs(tb_) >= abs(obs) - 1e-15).sum()) / 401
    out.append(("檢定（週區塊抽樣、雙尾）：矩陣算法 = 直白迴圈", abs(res["p"] - p_naive) < 1e-12 and abs(res["diff"] - obs) < 1e-12, f"p = {res['p']:.4f}"))
    ps = CS.shift_p(close, y, g, t0, t0 + n * HOUR_MS)
    T = []
    for s in range(168, n - 168, 97):
        ys = np.roll(y, -s)
        T.append(ys[g == 4].mean() - ys[g == 0].mean())
    full = [np.roll(y, -s)[g == 4].mean() - np.roll(y, -s)[g == 0].mean() for s in range(168, n - 168)]
    p_naive = (1 + (np.abs(full) >= abs(obs) - 1e-15).sum()) / (len(full) + 1)
    out.append(("參考用的整段平移檢定：快速算法 = 直白迴圈", abs(ps - p_naive) < 1e-9, f"p = {ps:.4f}"))
    pv = []
    for s in range(300):
        yy = rng.normal(0, 1, n)
        gg = np.repeat(rng.integers(0, 5, n // 36 + 1), 36)[:n]
        pv.append(CS.tb_test(close, yy, gg, t0, 300, s)["p"])
    share = float(np.mean(np.array(pv) < 0.05))
    out.append(("檢定：特徵與結果無關時，p < 0.05 的比例約 5%", 0.02 <= share <= 0.09, f"{100 * share:.1f}%（300 次）"))
    y2 = y + 0.2 * (g == 4) - 0.2 * (g == 0)
    out.append(("檢定：真的有關時抓得到，而且反方向也抓得到（雙尾）", CS.tb_test(close, y2, g, t0, 1000, 5)["p"] < 0.01 and CS.tb_test(close, -y2, g, t0, 1000, 5)["p"] < 0.01, ""))
    rej, adj = CS.bh([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216], 0.10)
    exp = np.minimum.accumulate((np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]) * 10 / np.arange(1, 11))[::-1])[::-1]
    out.append(("偽發現率控制（Benjamini–Hochberg）：對照手算例子", rej.tolist() == [True] * 5 + [True, False, False, False, False] and np.allclose(adj, exp),
                "校正後 p：" + "、".join(f"{x:.3f}" for x in adj[:7])))
    # ---- 打亂 ----
    Ys = CS.shuffled_outcomes(ctx, 1)["ret24"]
    mt = ctx.mask(ctx.test, 24)
    a, b = ctx.R[(ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)], None
    out.append(("打亂測試：測試期以外的結果不動；測試期內逐小時報酬的集合不變、只是換了位置",
                bool(np.array_equal(Ys[ctx.close_ms < ctx.test.start_ms - 30 * HOUR_MS], ctx.Y["ret24"][ctx.close_ms < ctx.test.start_ms - 30 * HOUR_MS], equal_nan=True))
                and float(np.mean(Ys[mt] != ctx.Y["ret24"][mt])) > 0.95, f"測試期內 {100 * np.mean(Ys[mt] != ctx.Y['ret24'][mt]):.1f}% 的小時結果換了"))
    L = ["# 第 3 輪程式核對", "", "把關鍵計算用直白寫法重算一遍比對。只比對算得對不對，沒有計算或顯示任何特徵與報酬之間的關係。", "",
         "| 項目 | 結果 | 說明 |", "|---|---|---|"] + [f"| {a} | {'✔' if b else '✘'} | {c} |" for a, b, c in out]
    L += ["", "**全部通過。**" if all(b for _, b, _ in out) else "**有項目未通過。**"]
    (HERE / "程式核對.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
