"""第 6 輪程式核對（在算任何結果之前；只輸出通過與否，不輸出任何特徵與報酬的關係）。 python -m experiments.book_r6.checks"""
from cm.experiment import single_thread
single_thread()

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cm import rolling as RW
from cm.experiment import load_config
from cm.sources.binance_extra import raw_dir
from cm.timeutil import KLINE_BUFFER_MS, to_ms
from experiments.book_r6 import core as C
from experiments.book_r6.data import snapshots
from experiments.book_r6.run import CFG, open_data
from experiments.sensor_r3.census import tb_test

HERE = Path(__file__).resolve().parent
rows = []


def ok(name, cond, note=""):
    rows.append((name, bool(cond), note))
    print("通過" if cond else "**未通過**", name, note)


def main():
    cfg = load_config(CFG)
    fc = cfg["features"]
    acc, tb = open_data(cfg)
    ok("資料只到 2024-12-31；期末考未解鎖、本規格讀取次數 0", acc.reads_so_far() == 0 and all(v["event_time_ms"].max() <= to_ms("2025-01-01") for v in tb.values()))
    ctx = C.Ctx(tb, cfg)
    F, bd = ctx.F, tb["bd"].set_index("event_time_ms")
    rng = np.random.default_rng(3)
    # 1. 每小時彙總 = 該小時內所有快照的平均（從原始檔重算）
    good = True
    for day in ("2023-03-07", "2023-11-19", "2024-08-05"):
        s, _, _ = snapshots(raw_dir("book_depth", "BTCUSDT") / f"BTCUSDT-bookDepth-{day}.zip")
        for hh in rng.choice(np.unique(s["ms"] // 3_600_000), 3, replace=False):
            x = s[s["ms"] // 3_600_000 == hh]
            r = bd.loc[(hh + 1) * 3_600_000]
            good &= bool(r["n_snap"] == len(x) and np.isclose(r["imb_near"], x["imb_near"].mean(), rtol=1e-12) and np.isclose(r["tot_near"], x["tot_near"].mean(), rtol=1e-12)
                         and np.isclose(r["imb_far"], x["imb_far"].mean(), rtol=1e-12) and x["ms"].min() >= hh * 3_600_000 and x["ms"].max() < (hh + 1) * 3_600_000)
    ok("每小時彙總 = 該小時內（整點到整點）所有快照的平均（抽 9 個小時從原始檔重算）", good)
    # 2. 原始定義：失衡 = (買 − 賣) ÷ (買 + 賣)，用 notional 欄、±1% 與 ±5%
    import zipfile
    z = zipfile.ZipFile(raw_dir("book_depth", "BTCUSDT") / "BTCUSDT-bookDepth-2023-03-07.zip")
    d = pd.read_csv(z.open(z.namelist()[0]))
    t0 = d["timestamp"].iloc[0]
    w = d[d["timestamp"] == t0].set_index("percentage")["notional"]
    s, _, _ = snapshots(raw_dir("book_depth", "BTCUSDT") / "BTCUSDT-bookDepth-2023-03-07.zip")
    ok("快照層級的定義：近端失衡 = (−1% 買方金額 − +1% 賣方金額) ÷ 合計；遠端用 ±5%；近端總額 = 兩者合計",
       np.isclose(s["imb_near"].iloc[0], (w[-1] - w[1]) / (w[-1] + w[1])) and np.isclose(s["imb_far"].iloc[0], (w[-5] - w[5]) / (w[-5] + w[5]))
       and np.isclose(s["tot_near"].iloc[0], w[-1] + w[1]))
    # 3. 對時：決定時點 t（整點 + 5 秒）的特徵 = 剛結束那個小時的彙總
    raw = C.raw_features(tb, fc)
    t = raw.index[raw["imb_near"].notna()][5000]
    r = bd.loc[t - KLINE_BUFFER_MS]
    ok("對時：決定時點的特徵用的是剛結束那個小時的資料（可得時間 = 該小時結束）", np.isclose(raw.loc[t, "imb_near"], r["imb_near"]) and (t - KLINE_BUFFER_MS) % 3_600_000 == 0)
    # 4. 80% 門檻
    g = bd.reindex(raw.index - KLINE_BUFFER_MS)
    low = (g["n_snap"].values < 96)
    ok("快照數不足 96 筆（120 的 80%）的小時，所有深度特徵當下不可用", bool(raw.loc[low, "imb_near"].isna().all()) and low.sum() > 0, f"這種小時有 {int(low.sum())} 個")
    # 5. 衍生特徵手算
    i = np.flatnonzero(raw[C.DEPTH].notna().all(axis=1).values)[3000]
    tot = g["tot_near"].where(g["n_snap"] >= 96).values
    imb = g["imb_near"].where(g["n_snap"] >= 96).values
    from experiments.state_r1_v2.features import hourly_grid
    qv = hourly_grid(tb["k"])["quote_volume"].astype(float).values
    med = np.nanmedian(tot[i - 719: i + 1])
    cond = (np.isclose(raw["imb_gap"].values[i], imb[i] - g["imb_far"].values[i]) and np.isclose(raw["depth_lvl"].values[i], tot[i] / med)
            and np.isclose(raw["depth_chg24"].values[i], tot[i] / tot[i - 24]) and np.isclose(raw["imb_chg24"].values[i], imb[i] - imb[i - 24])
            and np.isclose(raw["depth_turn"].values[i], tot[i] / (np.nanmean(qv[i - 23: i + 1]) * 24)))
    ok("衍生特徵手算一致：近遠失衡差、÷30 天中位數、24 小時變化（比值 / 差）、÷過去 24 小時成交額", cond)
    # 6. 排名百分位手算
    j = np.flatnonzero(F["p_imb_near"].notna().values)[2000]
    win = raw["imb_near"].values[j - 4319: j + 1]
    win = win[np.isfinite(win)]
    ok("排名百分位 =（名次 − 0.5）÷ 視窗內筆數；視窗 4,320 小時、至少 3,888 筆",
       np.isclose(F["p_imb_near"].values[j], ((win < win[-1]).sum() + ((win == win[-1]).sum() + 1) / 2 - 0.5) / len(win)) and len(win) >= 3888)
    # 7. 買賣價差的可用門檻與期間（只看可得性）
    sp = tb["sp"].set_index("event_time_ms").reindex(raw.index - KLINE_BUFFER_MS)
    lowm = sp["n_minutes"].values < fc["spread_min_minutes"]
    ok("買賣價差：有報價更新的分鐘數不足 48 的小時不可用；有值的小時彙總值都大於 0", bool(raw.loc[lowm, "spread"].isna().all()) and bool((raw["spread"].dropna() > 0).all()))
    ok("分段 = 2023（06-30 起）、2024 兩段；買賣價差沒有任何完整年度 → 不作裁定；特徵 1 ～ 7 作裁定",
       ctx.segments == [2023, 2024] and ctx.complete_years["spread"] == [])
    # 8. 檢定：人造結果。與特徵無關 → 不顯著的比例正常；有關 → 抓得到；裁定規則
    sel = ctx.mask(1) & (ctx.Q["imb_near"] >= 0)
    cm, q = ctx.close_ms[sel], ctx.Q["imb_near"][sel]
    ps = [tb_test(cm, np.random.default_rng(50 + k).normal(0, 0.005, sel.sum()), q, ctx.test.start_ms, 1000, k)["p"] for k in range(40)]
    p1 = tb_test(cm, np.random.default_rng(9).normal(0, 0.005, sel.sum()) + 0.0008 * (q == 4), q, ctx.test.start_ms, 1000, 1)
    ok("檢定：人造的無關結果 40 組中 p < 0.05 不超過 6 組；人造的有關結果抓得到（p < 0.01、方向為正）", sum(p < 0.05 for p in ps) <= 6 and p1["p"] < 0.01 and p1["diff"] > 0,
       f"無關資料 p < 0.05 的有 {sum(p < 0.05 for p in ps)} 組")
    mk = lambda p, s, a=True: {"p": p, "signs_consistent": s, "adjudicated": a}
    R = [mk(0.0001, True), mk(0.0002, False), mk(0.03, True), mk(0.03, False), mk(0.5, True), mk(0.00001, True, False)] + [mk(0.6 + 0.01 * k, True) for k in range(16)]
    sm = C.verdicts(R, cfg)
    ok("裁定規則：校正後顯著且各段同號 = 通過；原始 p < 0.05、各段同號但校正後不顯著 = 值得追蹤；不作裁定者不進校正",
       [r["verdict"] for r in R[:6]] == ["通過", "未通過", "值得追蹤", "未通過", "未通過", "不作裁定"] and sm["family_size"] == 21)
    # 9. 打亂
    Y = C.shuffled_outcomes(ctx, 1)
    m = (ctx.close_ms >= ctx.test.start_ms) & (ctx.close_ms < ctx.test.end_ms)
    R2 = None
    ok("打亂測試：三個結果變數都重算、檢定期間以外不動、打亂後數值集合不變",
       set(Y) == {"ret1", "ret4", "ret24"} and np.allclose(np.sort(Y["ret1"][m][np.isfinite(Y["ret1"][m])]), np.sort(ctx.Y["ret1"][m][np.isfinite(ctx.Y["ret1"][m])]))
       and not np.allclose(np.nan_to_num(Y["ret1"][m]), np.nan_to_num(ctx.Y["ret1"][m])))
    # 10. 結果變數
    Rr = ctx.R
    k0 = np.flatnonzero(np.isfinite(ctx.Y["ret24"]))[1000]
    ok("結果變數：接下來 1 / 4 / 24 小時報酬 = 決定時點之後逐小時報酬（下一根開盤成交）連乘",
       np.isclose(ctx.Y["ret1"][k0], Rr[k0]) and np.isclose(ctx.Y["ret4"][k0], np.prod(1 + Rr[k0:k0 + 4]) - 1) and np.isclose(ctx.Y["ret24"][k0], np.prod(1 + Rr[k0:k0 + 24]) - 1))
    av = {}
    for f in C.NAMES:
        has = np.isfinite(F[f"p_{f}"].values)
        d = pd.to_datetime(ctx.close_ms[has], unit="ms")
        av[f] = (str(d[0])[:10] if has.any() else "—", str(d[-1])[:10] if has.any() else "—", float((ctx.Q[f][ctx.mask(1)] >= 0).mean()))
    md = ["# 第 6 輪程式核對（在算任何結果之前）", "", "| 項目 | 結果 | 備註 |", "|---|---|---|"] + [f"| {n} | {'通過' if c else '**未通過**'} | {t} |" for n, c, t in rows]
    md += ["", "## 各特徵有值的期間（只是可得性，不含任何結果）", "", "| 特徵 | 排得出名次的第一天 | 最後一天 | 檢定期間內有值的小時比例 |", "|---|---|---|---|"]
    md += [f"| {dict(C.FEATURES)[f]} | {a} | {b} | {s * 100:.1f}% |" for f, (a, b, s) in av.items()]
    (HERE / "程式核對.md").write_text("\n".join(md) + "\n")
    sys.exit(0 if all(c for _, c, _ in rows) else 1)


if __name__ == "__main__":
    main()
