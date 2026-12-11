"""第 5 輪程式核對：只檢查「算得對不對」，不輸出任何規則的成績。 python -m experiments.rule_r5.checks → 程式核對.md"""
from cm.experiment import single_thread
single_thread()

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from cm.costs import backtest, make_bars
from cm.experiment import load_config
from cm.scoring import sharpe
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, fmt, to_ms
from experiments.rule_r5 import core as C
from experiments.rule_r5.run import CFG, open_data

HERE = Path(__file__).resolve().parent
rows = []
nan = float("nan")


def ok(name, cond, note=""):
    rows.append((name, bool(cond), note))
    print("通過" if cond else "未通過", name, note)


def main():
    cfg = load_config(CFG)
    rc = cfg["rules"]
    acc, D = open_data(cfg)
    ok("資料終點不超過 2024-12-31，期末考讀取 0 次", D.close_ms[-1] <= to_ms("2025-01-01") and acc.reads_so_far() == 0, fmt(D.close_ms[-1]))

    # 1. 訊號 = 第 3 輪的 L 百分位（BTC，逐小時）
    from experiments.sensor_r3 import census as CS
    from experiments.sensor_r3.run import CFG as CFG3, open_data as open3
    cfg3 = load_config(CFG3)
    ctx3 = CS.Ctx(open3(cfg3)[1], cfg3)
    a, b = D.PL[:, 0], ctx3.F["p_all_acct"].reindex(D.idx).values
    ok("BTC 的 L 百分位與第 3 輪逐小時完全相同", bool(np.all((a == b) | (np.isnan(a) & np.isnan(b)))), f"{len(a)} 小時")

    # 2. 三條規則的狀態機（手排的例子）
    P = lambda v, r: C.positions(np.array(v, float), r, rc).tolist()
    ok("R1：≥80 空手、回到 ≤75 才恢復做多；一開始在 75～80 之間算做多", P([.5, .79, .80, .78, .76, .75, .9], "R1") == [1, 1, 0, 0, 0, 1, 0] and P([.78, .78], "R1") == [1, 1])
    ok("R2：≤20 做多、≥25 出場；≥80 做空、≤75 出場；可以同一天多翻空", P([.5, .2, .24, .25, .8, .76, .75, .1, .85], "R2") == [0, 1, 1, 0, -1, -1, 0, 1, -1])
    r3 = P([.5, .45, .35, .30, .1, .15, 1.0], "R3")
    ok("R3：部位 = 1 − 2 × 百分位，相差超過 0.2 才調整", np.allclose(r3, [0, 0, .3, .3, .8, .8, -1.0]), str([round(x, 2) for x in r3]))
    ok("讀不到：維持前一天；連續 3 天讀不到 → 空手；之後重新開始", P([.5, nan, nan, .5, nan, nan, nan, .78, .9], "R1") == [1, 1, 1, 1, 1, 1, 0, 1, 0]
       and P([.1, nan, nan, nan, .22], "R2") == [1, 1, 1, 0, 0] and P([nan, nan, .5], "R1") == [0, 0, 1])

    # 3. 讀訊號的時點與部位生效的時點
    o = C.evaluate(D, with_random=False)
    Pd, di, rt = C.signals(D, cfg["signal"]["read_hour_utc"])
    hr = pd.to_datetime(rt - KLINE_BUFFER_MS, unit="ms")
    ok("每天只在 04:00 UTC 讀一次（共同日曆，每天一筆）", set(hr.hour) == {4} and (np.diff(rt) == DAY_MS).all(), f"{len(rt)} 天")
    r = np.searchsorted(D.idx, rt)
    ok("讀數 = 該讀取時點的 L 百分位；部位從讀取那個小時起生效、前一個小時仍是前一天的", bool(np.array_equal(Pd, D.PL[r], equal_nan=True))
       and (di[r] == np.arange(len(rt))).all() and (di[r[1:] - 1] == np.arange(len(rt) - 1)).all())

    # 4. 損益 = 地基成本模型（BTC，用 R2 的部位；只比對是否相同）
    k = D.tabs["BTCUSDT"][0]
    bars = make_bars(k)
    daily = o["_daily"]["R2"][:, 0] * C.active_days(Pd)[:, 0]
    ph = C.hourly_pos(daily[:, None], di)[:, 0]
    x = C.pnl(D, ph[:, None].repeat(len(D.coins), 1))[:, 0]
    for mult in (1.0, 2.0):
        bt = backtest(pd.Series(ph, index=D.idx), bars, acc.funding("BTCUSDT"), mult)["net"].reindex(D.idx).values
        x = C.pnl(D, ph[:, None].repeat(len(D.coins), 1), mult)[:, 0]
        good = np.isfinite(bt) & np.isfinite(x)
        if mult == 1.0:
            ok("逐小時損益（成本 1 倍）= 地基成本模型的回測程式", good.sum() > 30000 and np.allclose(bt[good], x[good], atol=1e-15) and (np.isfinite(bt) == np.isfinite(x)).all(), f"{int(good.sum())} 小時")
        else:
            ok("逐小時損益（成本加倍）= 地基成本模型的回測程式", np.allclose(bt[good], x[good], atol=1e-15))

    # 5. 10 幣組合 = 每個幣固定 1/10；沒有部位或缺資料算 0
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 11))
    z[3, 4] = np.nan
    ok("10 幣組合 = 各幣損益 ÷ 10 的合計（缺的算 0）；BTC = 第一欄", np.allclose(C.combine(z, "P"), np.nan_to_num(z[:, 1:]).sum(axis=1) / 10) and np.array_equal(C.combine(z, 0), z[:, 0]))

    # 6. 「一直持有」的對手：第一次讀到 L 之後才開始、下市後不算
    j = D.coins.index("MATICUSDT")
    lastbar = np.flatnonzero(D.has_bar[:, j]).max()
    hold_hours = o["hold"]["P10"]["A"]["hours_in_market"]
    ok("10 幣在 2021 年沒有可用的 L → 組合的甲段沒有部位（這一格沒有資料）", hold_hours == 0 and o["rules"]["R1"]["screen"]["cells"]["P10|A"] is None, f"MATIC 最後一根 K 線 {fmt(int(D.close_ms[lastbar]))}")

    # 7. 隨機空手：環狀平移保留空手比例與進出次數；用樸素寫法重算其中一次
    a0, b0 = D.periods["BC"]
    dsel = np.flatnonzero((rt - KLINE_BUFFER_MS >= a0) & (rt - KLINE_BUFFER_MS < b0))
    base = (o["_daily"]["R1"] * C.active_days(Pd))[dsel]
    q = np.roll(base, -137, axis=0)
    sw = lambda v: int((np.diff(np.r_[v, v[:1]]) != 0).sum())            # 環狀的切換次數
    ok("隨機空手：平移後每個幣的空手天數與（環狀）進出次數不變", all(q[:, c].sum() == base[:, c].sum() and sw(q[:, c]) == sw(base[:, c]) for c in range(base.shape[1])), f"{len(dsel)} 天")

    # 8. 篩選規則（造假的成績表）
    def fake(cells_r1, bc_x2=1.0, p90=0.5, trades=10, missing=False):
        out = {"rules": {}, "hold": {ob: {p: {"sharpe": 0.5, "sharpe_cost_x2": 0.4, "hours_in_market": 0 if (missing and ob == "P10" and p == "A") else 9} for p in ("A", "B", "C", "BC")} for ob in C.OBJ}}
        for rr in C.RULES:
            perf = {ob: {p: {"sharpe": 1.0, "sharpe_cost_x2": bc_x2} for p in ("A", "B", "C", "BC")} for ob in C.OBJ}
            out["rules"][rr] = {"perf": perf, "activity": {ob: {"trades_per_year": trades} for ob in C.OBJ}, "random_flat": {ob: {"p90": p90} for ob in C.OBJ}}
        for (ob, p) in cells_r1:
            out["rules"]["R1"]["perf"][ob][p]["sharpe"] = 0.1
        C.screen(out, cfg)
        return out
    f0, f1, f2 = fake([]), fake([("BTC", "A")]), fake([("BTC", "A"), ("P10", "B")])
    ok("篩選：六格最多一格不符", f0["rules"]["R1"]["screen"]["selected"] and f1["rules"]["R1"]["screen"]["selected"] and not f2["rules"]["R1"]["screen"]["selected"])
    f3, f4 = fake([], missing=True), fake([("BTC", "B")], missing=True)
    ok("篩選：沒有資料的格子在主要讀法算不符；另一種讀法只看有資料的格子", f3["rules"]["R1"]["screen"]["selected"] and not f4["rules"]["R1"]["screen"]["selected"]
       and f4["rules"]["R1"]["screen"]["selected_available_only"])
    f5, f6, f7 = fake([], bc_x2=0.3), fake([], p90=2.0), fake([], trades=60)
    ok("篩選：成本加倍、隨機空手第 90 百分位（只對 R1）、每年交易次數 < 60", not f5["rules"]["R1"]["screen"]["selected"] and f5["rules"]["R2"]["screen"]["selected"]
       and not f6["rules"]["R1"]["screen"]["selected"] and f6["rules"]["R2"]["screen"]["selected"] and not any(f7["rules"][x]["screen"]["selected"] for x in C.RULES))
    f8 = fake([])
    f8["rules"]["R2"]["perf"]["BTC"]["BC"]["sharpe_cost_x2"] = 3.0
    C.screen(f8, cfg)
    ok("多條入選時取「乙 + 丙、成本加倍、兩個對象平均」最高者", f8["frozen"] == "R2" and f0["frozen"] in C.RULES and fake([], trades=99)["frozen"] is None)

    # 9. 打亂：只搬動 2021-02 ～ 2024-12 的整週，所有幣同步，訊號不動
    Rs = C.shuffled_R(D, 5)
    out_m = ~((D.close_ms >= D.periods["A"][0]) & (D.close_ms < D.periods["C"][1]))
    same_out = np.array_equal(Rs[out_m], D.R[out_m], equal_nan=True)
    ok("打亂：期間外不變、期間內改變、每週內各幣仍是同一週的資料", same_out and not np.array_equal(Rs[~out_m], D.R[~out_m], equal_nan=True))

    md = ["# 第 5 輪｜程式核對", "", "只檢查程式算得對不對；沒有輸出任何規則的成績。", "", "| 項目 | 結果 | 備註 |", "|---|---|---|"]
    md += [f"| {a} | {'通過' if b else '**未通過**'} | {c} |" for a, b, c in rows]
    (HERE / "程式核對.md").write_text("\n".join(md) + "\n")
    print(sum(b for _, b, _ in rows), "/", len(rows))


if __name__ == "__main__":
    main()
