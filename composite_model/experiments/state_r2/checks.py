"""第 2 輪程式的獨立核對（直白重算一遍，和正式程式比）。只用 2021 年底以前的資料。
用法（在 composite_model/ 底下）：python -m experiments.state_r2.checks"""
from cm.experiment import single_thread
single_thread()

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.costs import FEE, SLIP
from cm.experiment import load_config
from cm.timeutil import DAY_MS, HOUR_MS, WEEK_MS, to_ms
from experiments.state_r1_v2.features import build_features as bf1
from experiments.state_r2 import pipeline as PL
from experiments.state_r2.run import CFG


def main():
    cfg = load_config(CFG)
    acc = DataAccess(cfg["spec_id"], to_ms(cfg["holdout_start"]), data_end_ms=to_ms("2021-12-25"))
    k, f = acc.klines(), acc.funding()
    ctx = PL.Ctx(k, f, cfg, "rehearsal_rounds")
    F, rng, out = ctx.F, np.random.default_rng(0), []
    # 1) F1 與第 1 輪的特徵程式逐欄一致（定義不變）。唯一允許的差別：地基 v1.1 的 2.3（視窗可用 ≥ 99% 即可計算）
    #    讓 720 小時視窗在資料最開頭提早 7 小時有值；這 7 個值離開 180 天排名視窗之後，兩邊必須完全相同。
    old = bf1(k, f, {**cfg["features"]})
    cols = [c for c in old.columns if c in F.columns]
    extra = np.zeros(len(F), bool)
    for c in cols:
        if c.startswith("raw_"):
            extra |= F[c].notna().values & old[c].isna().values
    n_extra = int(extra.sum())
    last_extra = int(np.flatnonzero(extra).max()) if n_extra else -1
    tail = np.arange(len(F)) > last_extra + cfg["features"]["rank_hours"]
    d = max(float(np.nanmax(np.abs(F[c].values[tail] - old[c].values[tail]))) for c in cols)
    same_nan = all((F[c].isna().values[tail] == old[c].isna().values[tail]).all() for c in cols)
    early_ok = all(not (F[c].isna().values & old[c].notna().values).any() for c in cols) and last_extra < 24 * 40
    out.append(("F1 五個特徵與第 1 輪程式一致（資料最開頭幾個小時因新的 99% 規則提早有值，影響消失後完全相同）", d < 1e-9 and same_nan and early_ok,
                f"{len(cols)} 欄；原始值提早有值 {n_extra} 小時；{int(tail.sum()):,} 小時完全相同（最大差 {d:.1e}）"))
    # 2) 主動買賣量差：直白重算
    g = k.set_index("available_time_ms")
    bad = 0
    for t in rng.choice(F.index[F["raw_tbi72"].notna().values], 300, replace=False):
        for h in (24, 72):
            w = g[(g.index <= t) & (g.index > t - h * HOUR_MS)]
            v = (2 * w["taker_buy_volume"].sum() - w["volume"].sum()) / w["volume"].sum()
            bad += abs(v - F.loc[t, f"raw_tbi{h}"]) > 1e-12
    out.append(("主動買賣量差 24 / 72 小時：300 個時點直白重算", bad == 0, f"不一致 {bad}"))
    # 3) 每天 00:00 檢查：部位只在檢查點變動
    pos = PL.trend_hold(F["ret168"].values, ctx.chk, ctx.start_i)
    ch = np.flatnonzero(np.diff(pos) != 0) + 1
    ok3 = bool(ctx.chk[ch].all() and (pos[:ctx.start_i] == 0).all())
    i = rng.choice(np.flatnonzero(ctx.chk & (np.arange(ctx.n) >= ctx.start_i)), 200)
    ok3 &= bool((pos[i] == np.sign(F["ret168"].values[i])).all())
    out.append(("慢速趨勢：只在每天 00:00 換方向，方向 = 過去 168 小時報酬的正負", ok3, f"換方向 {len(ch)} 次"))
    des = rng.uniform(0, 2, ctx.n)
    pb = PL.hold(des, ctx.chk, ctx.start_i, 0.1)
    cur, okb = 0.0, True
    for j in np.flatnonzero(ctx.chk):
        if j < ctx.start_i:
            continue
        if abs(des[j] - cur) > 0.1:
            cur = des[j]
        okb &= pb[j] == cur and pb[min(j + 23, ctx.n - 1)] == cur
    out.append(("部位大小：相差超過 0.1 才調整，其餘維持", bool(okb), ""))
    # 4) 目標波動校準：訓練期平均倍數 = 1
    x = rng.lognormal(0, 0.5, 5000)
    c = PL.calibrate(x, 2.0)
    out.append(("目標波動校準：平均倍數 = 1（上限 2）", abs(np.minimum(c / x, 2).mean() - 1) < 1e-9, f"{np.minimum(c / x, 2).mean():.10f}"))
    # 5) 接下來 24 小時報酬 / 波動：直白重算
    o = ctx.bars["open"]
    bad = 0
    for t in rng.choice(ctx.idx[np.isfinite(ctx.Y["ret24"])], 300, replace=False):
        j = o.index.get_loc(t)
        r = o.iloc[j + 25] / o.iloc[j + 1] - 1
        hr = o.iloc[j + 2: j + 26].values / o.iloc[j + 1: j + 25].values - 1
        ii = np.searchsorted(ctx.idx, t)
        bad += abs(r - ctx.Y["ret24"][ii]) > 1e-12 or abs(np.sqrt((hr ** 2).sum()) - ctx.Y["vol24"][ii]) > 1e-12
    out.append(("接下來 24 小時報酬與波動：300 個時點直白重算", bad == 0, f"不一致 {bad}"))
    # 6) 尺甲的抽樣：與直白迴圈一致；無關時 p 值不偏小、有關時抓得到
    n = 60 * 168
    close = ctx.test_all.start_ms + np.arange(n) * HOUR_MS
    y = rng.normal(0, 1, n)
    gk = np.repeat(rng.integers(0, 3, n // 24), 24)
    res = PL.perm_test(close, y, gk, ctx.test_all.start_ms, 500, 11)
    draws = np.random.default_rng(11).integers(0, 60, size=(500, 60))
    tb = []
    for b in range(500):
        yb = np.concatenate([y[w * 168:(w + 1) * 168] for w in draws[b]])
        mm = [yb[gk == q].mean() for q in range(3)]
        tb.append(max(mm) - min(mm))
    p_naive = (1 + (np.array(tb) >= res["stat"] - 1e-15).sum()) / 501
    out.append(("尺甲抽樣：矩陣算法 = 直白迴圈", abs(p_naive - res["p"]) < 1e-12, f"p = {res['p']:.4f}"))
    ps = [PL.perm_test(close, rng.normal(0, 1, n), np.repeat(rng.integers(0, 3, n // 48), 48), ctx.test_all.start_ms, 300, s)["p"] for s in range(200)]
    out.append(("尺甲：狀態與結果無關時，p < 0.05 的比例約 5%", 0.01 <= np.mean(np.array(ps) < 0.05) <= 0.10, f"{100 * np.mean(np.array(ps) < 0.05):.1f}%（200 次）"))
    y2 = y + 0.15 * (gk == 2)
    out.append(("尺甲：真的有關時抓得到", PL.perm_test(close, y2, gk, ctx.test_all.start_ms, 1000, 5)["p"] < 0.01, ""))
    # 7) 快速損益算法 = 地基回測
    p = PL.trend_hold(F["ret72"].values, ctx.chk, ctx.start_i)
    b = ctx.bt(p)
    rows = np.arange(ctx.start_i, ctx.n)
    r = ctx.R.values[rows]
    fast = PL.fast_net(p[rows][None, :], np.where(np.isfinite(r), r, 0), ctx.FUND.values[rows])[0]
    okf = np.isfinite(r)
    out.append(("隨機版本用的快速損益算法 = 地基回測", bool(np.allclose(fast[okf], b["net"].values[rows][okf], atol=1e-14)), ""))
    j = rng.choice(np.flatnonzero(okf), 5)
    manual = [p[rows][q] * r[q] - p[rows][q] * ctx.FUND.values[rows][q] - (FEE + SLIP) * abs(p[rows][q] - (p[rows][q - 1] if q else 0)) for q in j]
    out.append(("逐小時損益公式手算", bool(np.allclose(manual, fast[j])), ""))
    # 8) 隨機在場序列：在場比例與換手率符合設定
    z = PL.markov_in_out(400, 1000, 0.3, 0.05, np.random.default_rng(3))
    out.append(("隨機在場序列：在場比例與換手率符合設定", abs(z.mean() - 0.3) < 0.02 and abs((z[:, 1:] != z[:, :-1]).mean() - 0.05) < 0.005,
                f"在場 {100 * z.mean():.1f}%、換手 {100 * (z[:, 1:] != z[:, :-1]).mean():.2f}%"))
    L = ["# 第 2 輪程式核對（只用 2021 年底以前的資料）", "", "| 項目 | 結果 | 說明 |", "|---|---|---|"] + [f"| {a} | {'✔' if b else '✘'} | {c} |" for a, b, c in out]
    L += ["", "**全部通過。**" if all(b for _, b, _ in out) else "**有項目未通過。**"]
    (PL.__file__ and __import__("pathlib").Path(__file__).resolve().parent / "程式核對.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
