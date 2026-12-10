"""第 4 輪程式核對：只檢查「算得對不對」，不輸出任何新幣的特徵與報酬的關係。
python -m experiments.confirm_r4.checks   → 程式核對.md"""
from cm.experiment import single_thread
single_thread()

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cm.experiment import load_config
from cm.scoring import Period
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, fmt, to_ms
from experiments.confirm_r4 import core as C
from experiments.confirm_r4.run import CFG, open_data

HERE = Path(__file__).resolve().parent
rows = []


def ok(name, cond, note=""):
    rows.append((name, bool(cond), note))
    print("通過" if cond else "未通過", name, note)


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def fake(n_days=140, nc=30, seed=0):
    """合成資料（純雜訊）做成和正式資料一樣的結構。"""
    rng = np.random.default_rng(seed)
    n = n_days * 24
    t0 = to_ms("2022-01-01")
    close = t0 + np.arange(n) * HOUR_MS
    D = SimpleNamespace()
    D.cfg = load_config(CFG)
    D.coins = [f"C{i:02d}" for i in range(nc)]
    D.ci = {s: i for i, s in enumerate(D.coins)}
    D.fixed = D.coins[:10]
    D.idx, D.close_ms = close + KLINE_BUFFER_MS, close
    D.R = rng.normal(0, 0.01, (n, nc))
    D.OP = np.vstack([np.ones(nc), np.cumprod(1 + D.R, axis=0)])[:n]          # OP[i+1]/OP[i] − 1 = R[i−1]… 見下方核對
    D.X = {k: rng.normal(size=(n, nc)) for k in ("raw_T", "raw_L")}
    D.X["raw_T"][rng.random((n, nc)) < 0.1] = np.nan
    D.X["p_T"], D.X["p_L"] = rng.random((n, nc)), rng.random((n, nc))
    D.MEM = rng.random((n, nc)) < 0.8
    D.hz = {"ret24": 24, "ret72": 72}
    D.Y = {k: C.wide_outcome(D.R, H) for k, H in D.hz.items()}
    D.test = Period("test", t0, t0 + n_days * DAY_MS)
    D.years = [2022]
    D.year_of = pd.to_datetime(close, unit="ms").year.values
    D.hour_of = pd.to_datetime(close, unit="ms").hour.values
    D.FUND = {s: pd.DataFrame({"event_time_ms": close[::8], "funding_rate": rng.normal(0, 1e-4, len(close[::8]))}) for s in D.coins}
    D.mask = lambda H: D.test.mask(D.idx, H + 1)
    return D


def main():
    cfg = load_config(CFG)
    acc, D = open_data(cfg)
    ok("資料終點不超過 2024-12-31，期末考讀取 0 次", D.close_ms[-1] <= to_ms("2025-01-01") and acc.reads_so_far() == 0, fmt(D.close_ms[-1]))

    # 1. 特徵定義與第 3 輪完全相同：用新程式重算 BTC，逐小時比對第 3 輪的特徵表
    from experiments.sensor_r3 import census as CS
    from experiments.sensor_r3.run import CFG as CFG3, open_data as open3
    cfg3 = load_config(CFG3)
    _, tb3 = open3(cfg3)
    ctx3 = CS.Ctx(tb3, cfg3)
    j = D.ci["BTCUSDT"]
    F3 = ctx3.F.reindex(D.idx)
    pairs = [("raw_T", "raw_tbi24"), ("p_T", "p_tbi24"), ("raw_L", "raw_all_acct"), ("p_L", "p_all_acct")]
    ok("BTC 的 T、L（原始值與排名百分位）與第 3 輪逐小時完全相同", all(same(D.X[a][:, j], F3[b].values) for a, b in pairs), f"{len(D.idx)} 小時 × 4 欄")
    ok("BTC 的後續 24 小時報酬與第 3 輪完全相同", same(D.Y["ret24"][:, j], pd.Series(ctx3.Y["ret24"], index=ctx3.idx).reindex(D.idx).values))

    # 2. 檢定程式：只放 BTC 一個幣時，結果必須等於第 3 輪已公布的數字
    r3 = json.loads((HERE.parent / "sensor_r3" / "output" / "main" / "結果.json").read_text())
    for f, key, fi in (("T", "tbi24", 5), ("L", "all_acct", 13)):
        old = next(x for x in r3["census"]["ret24"] if x["feature"] == key)
        y, q = D.Y["ret24"][:, j], C.quintile(D.X[f"p_{f}"][:, j])
        sel = D.mask(24) & np.isfinite(y) & np.isin(D.year_of, old["years_used"])
        r = C.pooled_test([(D.close_ms[sel], y[sel], q[sel])], to_ms(f"{min(old['years_used'])}-01-01"), 5000, cfg3["seed"] + 31 * fi)
        ok(f"單一幣（BTC）的 {f}：差距與 p 值等於第 3 輪結果", abs(r["diff"] - old["diff"]) < 1e-15 and abs(r["p"] - old["p"]) < 1e-15, f"p = {r['p']:.4f}")

    # 3. 後續報酬 = 成交價相除（下一根開盤 → 24 / 72 小時後的開盤），在真實資料上隨機抽點
    rng = np.random.default_rng(1)
    bad = n = 0
    for _ in range(600):
        jj = int(rng.integers(len(D.coins)))
        i = int(rng.integers(0, len(D.idx) - 80))
        for t, H in D.hz.items():
            a = D.Y[t][i, jj]
            seg = D.OP[i + 1: i + H + 2, jj]
            if np.isfinite(a):
                n += 1
                bad += not (np.isfinite(seg).all() and abs(a - (seg[-1] / seg[0] - 1)) < 1e-9)
    ok("後續報酬 = 下一根開盤到 H 小時後開盤的漲跌幅", bad == 0 and n > 300, f"{n} 點")

    # 4. 動態名單矩陣 = 名單檔
    u = json.loads(C.LIST.read_text())
    bad = 0
    for m in u["dynamic_monthly"]:
        st = to_ms(m["month"] + "-01")
        for dt in (0, 5 * DAY_MS + 7 * HOUR_MS, 27 * DAY_MS + 23 * HOUR_MS):
            i = int(np.searchsorted(D.close_ms, st + dt))
            bad += {D.coins[k] for k in np.flatnonzero(D.MEM[i])} != set(m["symbols"])
    i = int(np.searchsorted(D.close_ms, to_ms("2022-01-01"))) - 1
    ok("動態名單：每月成員與名單檔一致；月初 00:00 才換；2022 年以前沒有名單", bad == 0 and not D.MEM[i].any() and len(u["dynamic_monthly"]) == 36)
    ok("固定名單 10 個、不含 BTC、與存檔一致", len(D.fixed) == 10 and "BTCUSDT" not in D.fixed and D.fixed == u["fixed"])

    # 5. 確認甲的檢定：多個幣時 = 樸素寫法（合成資料）
    S = fake()
    q = {s: C.quintile(S.X["p_T"][:, S.ci[s]]) for s in S.fixed[:3]}
    t0 = to_ms("2022-01-01")
    m = S.mask(24)
    items = [(S.close_ms[m & np.isfinite(S.Y["ret24"][:, S.ci[s]])], S.Y["ret24"][m & np.isfinite(S.Y["ret24"][:, S.ci[s]]), S.ci[s]],
              q[s][m & np.isfinite(S.Y["ret24"][:, S.ci[s]])]) for s in S.fixed[:3]]
    r = C.pooled_test(items, t0, 40, 7)
    nW = r["n_weeks"]
    draws = np.random.default_rng(7).integers(0, nW, size=(40, nW))
    Tb = []
    for b in range(40):
        ds = []
        for cm_, y, qq in items:
            w = (cm_ - t0) // WEEK_MS
            h = ((cm_ - t0) % WEEK_MS) // HOUR_MS
            look = {(int(a), int(c)): v for a, c, v in zip(w, h, y)}
            hi, lo = [], []
            for a, c, g in zip(w, h, qq):
                v = look.get((int(draws[b, int(a)]), int(c)))
                if v is not None and g == 4:
                    hi.append(v)
                if v is not None and g == 0:
                    lo.append(v)
            ds.append(np.mean(hi) - np.mean(lo))
        Tb.append(np.mean(ds))
    obs = np.mean([y[qq == 4].mean() - y[qq == 0].mean() for _, y, qq in items])
    p = (1 + sum(abs(x) >= abs(obs) - 1e-15 for x in Tb)) / 41
    ok("確認甲：多幣檢定（同一週所有幣一起抽）= 樸素逐筆寫法", abs(r["diff"] - obs) < 1e-15 and abs(r["p"] - p) < 1e-12)

    # 6. 確認乙：每個時點的差距 = 樸素寫法（合成資料）；門檻與略過計數
    rws = np.flatnonzero(S.mask(24) & np.isin(S.hour_of, [0, 8, 16]))
    d, st, nv = C.cross_points(S, "T", S.Y["ret24"], rws)
    bad = 0
    for a, i in enumerate(rws[:200]):
        df = pd.DataFrame({"x": S.X["raw_T"][i], "y": S.Y["ret24"][i], "mem": S.MEM[i]}, index=S.coins)
        df = df[df["mem"] & df["x"].notna()].sort_values("x", kind="stable")
        k = len(df) // 5
        if len(df) < 15:
            bad += st[a] != 1
        else:
            bad += abs(d[a] - (df["y"].iloc[-k:].mean() - df["y"].iloc[:k].mean())) > 1e-12
    S2 = fake(seed=3)
    S2.MEM[:] = False
    S2.MEM[:, :14] = True
    _, st2, _ = C.cross_points(S2, "L", S2.Y["ret24"], rws)
    ok("確認乙：每個時點的差距 = 樸素寫法；有值的幣少於 15 個就略過", bad == 0 and (st2 == 1).all(), "200 點")
    ok("確認乙：時點只取每天 00:00、08:00、16:00 UTC", set(pd.to_datetime(S.close_ms[rws], unit="ms").hour) == {0, 8, 16})

    # 7. 檢定的校準（合成雜訊）：p < 0.05 的比例應接近 5%；有訊號時抓得到
    rng = np.random.default_rng(5)
    pa, pb = [], []
    for k in range(200):
        S = fake(n_days=140, seed=100 + k)
        rr = C.test_A(S, "T", "ret24", n_boot=300, seed_off=k, per_coin=False)
        pa.append(rr["p"])
        pb.append(C.test_B(S, "L", "ret24", n_boot=300, seed_off=k)["p"])
    fa, fb = float(np.mean(np.array(pa) < 0.05)), float(np.mean(np.array(pb) < 0.05))
    ok("校準：純雜訊下 p < 0.05 的比例（確認甲、確認乙）接近 5%", fa <= 0.10 and fb <= 0.10, f"甲 {fa:.1%}、乙 {fb:.1%}")
    S = fake(seed=9)
    S.R = S.R + 0.008 * (np.nan_to_num(np.roll(S.X["raw_L"], 2, axis=0)) > 0.8)
    S.Y = {k: C.wide_outcome(S.R, H) for k, H in S.hz.items()}
    S.X["p_L"] = (pd.DataFrame(S.X["raw_L"]).rank(pct=True)).values
    ra, rb = C.test_A(S, "L", "ret24", n_boot=500, per_coin=False), C.test_B(S, "L", "ret24", n_boot=500)
    ok("檢定力：放進已知訊號時兩種檢定都抓得到、方向正確", ra["p"] < 0.05 and rb["p"] < 0.05 and ra["diff"] > 0 and rb["diff"] > 0, f"p = {ra['p']:.3f}、{rb['p']:.3f}")

    # 8. 裁定規則
    mk = lambda f, p, d, ys: {"feature": f, "p": p, "diff": d, "adjudicated": True, "years_used": [2022, 2023, 2024],
                              "yearly": {str(y): {"diff": v} for y, v in zip((2022, 2023, 2024), ys)}}
    ex = [mk("T", 0.01, 1, (1, 1, 1)), mk("L", 0.02, 1, (1, 1, 1)), mk("T", 0.04, 1, (1, -1, 1)), mk("L", 0.5, -1, (-1, -1, -1))]
    C.decide(ex, cfg)
    ok("裁定：校正後顯著 + 方向同第 3 輪 + 各年同向才算確認", [x["verdict"] for x in ex] == ["確認", "未確認", "未確認", "未確認"], str([round(x["p_adjusted"], 3) for x in ex]))

    # 9. 打亂測試的性質：只搬動整週、特徵不動、所有幣同步
    Y = C.shuffled_Y(D, 123)
    mt = (D.close_ms >= D.test.start_ms) & (D.close_ms < D.test.end_ms)
    ok("打亂：測試期以外不變；測試期內確實改變", same(Y[~mt][:-200], D.Y["ret24"][~mt][:-200]) and not same(Y[mt], D.Y["ret24"][mt]))

    # 10. 可交易性粗估 = 樸素逐日寫法（合成資料）
    S = fake(seed=11)
    S.OP = np.vstack([np.ones(len(S.coins)), np.cumprod(1 + S.R, axis=0)])[:len(S.idx)]
    t = C.trade(S, "T", +1)
    days = np.flatnonzero(S.test.mask(S.idx, 25) & (S.hour_of == 0))
    prev, pnl = np.zeros(len(S.coins)), []
    for i in days:
        df = pd.DataFrame({"x": S.X["raw_T"][i], "mem": S.MEM[i]})
        df = df[df["mem"] & df["x"].notna()].sort_values("x", kind="stable")
        w = np.zeros(len(S.coins))
        k = len(df) // 5
        if len(df) >= 15:
            w[df.index[-k:]] = 0.5 / k
            w[df.index[:k]] = -0.5 / k
        r = S.OP[i + 25] / S.OP[i + 1] - 1
        fu = np.array([S.FUND[s]["funding_rate"].values[(S.FUND[s]["event_time_ms"].values > S.idx[i]) & (S.FUND[s]["event_time_ms"].values <= S.idx[i + 24])].sum() for s in S.coins])
        pnl.append((w * r).sum() - (w * fu).sum() - 0.0007 * np.abs(w - prev).sum())
        prev = w
    pnl = np.array(pnl)
    ok("可交易性粗估：扣成本後的年化報酬與夏普值 = 樸素逐日寫法", abs(t["net"]["ann_return"] - pnl.mean() * 365) < 1e-9 and abs(t["net"]["sharpe"] - pnl.mean() / pnl.std() * np.sqrt(365)) < 1e-9)

    md = ["# 第 4 輪｜程式核對", "", "只檢查程式算得對不對；沒有輸出任何新幣的特徵與後續報酬的關係。", "", "| 項目 | 結果 | 備註 |", "|---|---|---|"]
    md += [f"| {a} | {'通過' if b else '**未通過**'} | {c} |" for a, b, c in rows]
    (HERE / "程式核對.md").write_text("\n".join(md) + "\n")
    print(sum(b for _, b, _ in rows), "/", len(rows))


if __name__ == "__main__":
    main()
