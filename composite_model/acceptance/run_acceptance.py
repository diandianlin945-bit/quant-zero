"""地基驗收（規格 1.8）五項。用法（在 composite_model/ 底下）： python -m acceptance.run_acceptance"""
from cm.experiment import single_thread
single_thread()

import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cm import quality
from cm.access import DataAccess, HoldoutLocked
from cm.costs import make_bars, backtest, FEE, SLIP
from cm.experiment import Run, load_config, dir_fingerprint
from cm.leakcheck import truncation_test, delay_test, shuffle_klines, shuffle_verdict
from cm.scoring import Period, sharpe, stats
from cm.store import ROOT, RAW, read_log
from cm.timeutil import to_ms, DAY_MS, HOUR_MS, fmt

CFG_PATH = ROOT / "acceptance" / "demo_config.yaml"


# ---- 示範用特徵：一個乾淨、一個故意偷看未來 ----
def demo_features(klines, funding):
    b = make_bars(klines)
    lc = np.log(b["close"])
    return pd.DataFrame({
        "clean_mom72": lc - lc.shift(72),            # 過去 72 小時報酬（乾淨）
        "LEAK_next_ret": lc.shift(-1) - lc,          # 下一小時的報酬（故意偷看未來）
    })


def probe_pnl(klines, funding, col, delay=0, gross=False):
    """探針打法：特徵為正做多、為負做空。"""
    f = demo_features(klines, funding)[col].shift(delay)
    bt = backtest(np.sign(f), make_bars(klines), funding)
    return bt["gross"] if gross else bt["net"]


def demo_experiment(out_dir):
    cfg = load_config(CFG_PATH)
    run = Run(CFG_PATH, out_dir)
    acc = DataAccess(cfg["spec_id"], to_ms(cfg["holdout_start"]), data_end_ms=to_ms(cfg["data_end"]))
    k, f = acc.klines(cfg["symbol"]), acc.funding(cfg["symbol"])
    win = Period("demo", to_ms(cfg["window"][0]), to_ms(cfg["window"][1]) + DAY_MS)
    res = {"leak_demo": {}}
    # 1) 截斷測試
    tr = truncation_test(demo_features, k, f, n=cfg["n_truncation_points"], seed=cfg["seed"], t_min=win.start_ms)
    for col in ("clean_mom72", "LEAK_next_ret"):
        r = {"truncation": {"n_tested": tr["n_tested"], "caught": col in tr["mismatch_columns"]}}
        # 2) 延遲測試
        p0, p1 = probe_pnl(k, f, col), probe_pnl(k, f, col, delay=1)
        m = win.mask(p0.index.values)
        r["delay"] = delay_test(p0[m], p1[m], seed=cfg["seed"])
        # 3) 打亂測試
        sh = []
        for i in range(cfg["n_shuffles"]):
            ks = shuffle_klines(k, cfg["seed"] + i)
            g = probe_pnl(ks, f, col, gross=True)
            sh.append(sharpe(g[win.mask(g.index.values)].values))
        r["shuffle"] = shuffle_verdict(sh)
        r["caught_by"] = [n for n, bad in (("截斷測試", r["truncation"]["caught"]), ("延遲測試", not r["delay"]["pass"]),
                                           ("打亂測試", not r["shuffle"]["pass"])) if bad]
        res["leak_demo"][col] = r
        run.log(f"{col}: 被抓到的檢查 = {r['caught_by']}")
    # 買進持有
    bars = make_bars(k)
    m = win.mask(bars.index.values)
    pos = pd.Series(np.where(bars.index.values >= bars.index.values[m][0], 1.0, 0.0), index=bars.index)  # 區間第一個小時才進場
    bt = backtest(pos, bars, f)
    res["buy_hold"] = {**stats(bt["net"][m].values), "sum_gross": float(bt["gross"][m].sum()),
                       "sum_funding": float(bt["funding"][m].sum()), "sum_cost": float(bt["cost"][m].sum()),
                       "first_t": int(bt.index.values[m][0]), "last_t": int(bt.index.values[m][-1])}
    bt[m].to_csv(run.out / "買進持有_逐小時.csv")
    run.save_json("結果.json", res)
    return res


def hand_buy_hold(cfg, first_t, last_t):
    """手算：直接讀原始壓縮檔，用最直白的迴圈重算，不經過任何地基程式。"""
    rows, fr = [], []
    for z in sorted((RAW / "binance_um" / "klines_1h" / cfg["symbol"]).glob("*.zip")):
        txt = zipfile.ZipFile(z).read(zipfile.ZipFile(z).namelist()[0]).decode().splitlines()
        rows += [(int(l.split(",")[0]), float(l.split(",")[1])) for l in txt if l[:1].isdigit()]
    for z in sorted((RAW / "binance_um" / "funding" / cfg["symbol"]).glob("*.zip")):
        txt = zipfile.ZipFile(z).read(zipfile.ZipFile(z).namelist()[0]).decode().splitlines()
        fr += [(int(l.split(",")[0]), float(l.split(",")[2])) for l in txt if l[:1].isdigit()]
    opens = dict(rows)                                   # 開盤時間 → 開盤價
    equity, n, sum_f = 1.0, 0, 0.0
    rets = []
    t = first_t
    while t <= last_t:
        open_k = t - 5000 - HOUR_MS                       # 第 k 根的開盤時間
        o1, o2 = opens[open_k + HOUR_MS], opens[open_k + 2 * HOUR_MS]
        fund = sum(r for (e, r) in fr if t < e <= t + HOUR_MS)
        cost = (FEE + SLIP) if n == 0 else 0.0            # 只有第一次進場付一次成本
        r = (o2 / o1 - 1) - fund - cost
        rets.append(r)
        equity *= 1 + r
        sum_f += fund
        n += 1
        t += HOUR_MS
    rets = np.array(rets)
    return {"total_return": equity - 1, "hours": n, "sum_funding": -sum_f,
            "sharpe": rets.mean() / rets.std() * np.sqrt(8760),
            "price_ratio_check": opens[last_t - 5000 + HOUR_MS] / opens[first_t - 5000] - 1}


def lock_demo():
    spec = f"demo-lock-{int(time.time())}"
    hs, end = to_ms("2023-01-01"), to_ms("2024-01-01")
    steps = []
    a = DataAccess(spec, hs, data_end_ms=end)
    k = a.klines()
    steps.append(("上鎖狀態下讀資料", f"最後一筆事件時間 {fmt(k.event_time_ms.max())}（期末考起點 {fmt(hs)} 之後的資料讀不到）",
                  bool(k.event_time_ms.max() < hs)))
    try:
        a.unlock_holdout("please")
        steps.append(("亂下指令想解鎖", "竟然成功", False))
    except HoldoutLocked as e:
        steps.append(("亂下指令想解鎖", f"被拒絕：{e}", True))
    n = a.unlock_holdout(f"UNLOCK-HOLDOUT {spec}")
    k = a.klines()
    steps.append(("下明確指令解鎖", f"第 {n} 次讀取已記錄；現在最後一筆事件時間 {fmt(k.event_time_ms.max())}",
                  bool(n == 1 and k.event_time_ms.max() >= hs)))
    b = DataAccess(spec, hs, data_end_ms=end)
    try:
        b.unlock_holdout(f"UNLOCK-HOLDOUT {spec}")
        steps.append(("同一份規格想讀第二次", "竟然成功", False))
    except HoldoutLocked as e:
        steps.append(("同一份規格想讀第二次", f"被拒絕：{e}", True))
    logs = [r for r in read_log("holdout_access") if r["spec_id"] == spec]
    steps.append(("讀取紀錄", f"紀錄檔共 {len(logs)} 筆（1 筆錯誤指令被拒、1 筆核准、1 筆超過次數被拒）",
                  len(logs) == 3 and sum(r["granted"] for r in logs) == 1))
    return steps


def main():
    cfg = load_config(CFG_PATH)
    out = ROOT / "acceptance" / "output"
    shutil.rmtree(out, ignore_errors=True)
    q = quality.run(cfg["symbol"])
    r1 = demo_experiment(out / "run1")
    r2 = demo_experiment(out / "run2")
    fp1, fp2 = dir_fingerprint(out / "run1"), dir_fingerprint(out / "run2")
    bh = r1["buy_hold"]
    hand = hand_buy_hold(cfg, bh["first_t"], bh["last_t"])
    lock = lock_demo()

    k = q["klines_1h"]
    ok1 = k["missing_bars"] == 0 and k["duplicates"] == 0 and not k["ohlc_inconsistent"] and q["second_source"]["available"]
    leak, clean = r1["leak_demo"]["LEAK_next_ret"], r1["leak_demo"]["clean_mom72"]
    ok2 = len(leak["caught_by"]) == 3 and len(clean["caught_by"]) == 0
    ok3 = (abs(bh["total_return"] - hand["total_return"]) < 1e-9 and bh["hours"] == hand["hours"]
           and abs(bh["sharpe"] - hand["sharpe"]) < 1e-9 and abs(bh["sum_funding"] - hand["sum_funding"]) < 1e-12)
    ok4 = fp1 == fp2 and len(fp1) >= 3
    ok5 = all(s[2] for s in lock)
    mark = lambda b: "✔ 通過" if b else "✘ 未通過"
    L = ["# 地基驗收報告（規格 1.8）", "", "本報告由 `python -m acceptance.run_acceptance` 自動產生。", "",
         "| 項目 | 結果 |", "|---|---|",
         f"| 1. 資料下載完成，品質報告與缺口清單 | {mark(ok1)} |",
         f"| 2. 故意偷看未來的假特徵，三項防偷看檢查都抓得到 | {mark(ok2)} |",
         f"| 3. 買進持有的評分數字與手算一致 | {mark(ok3)} |",
         f"| 4. 同一設定檔連跑兩次，輸出完全相同 | {mark(ok4)} |",
         f"| 5. 期末考上鎖機制示範 | {mark(ok5)} |", "",
         "## 1. 資料",
         f"- K 線 {k['rows']:,} 根（{k['first_open']} ～ {k['last_open']}），缺漏 {k['missing_bars']}、重複 {k['duplicates']}、價格關係異常 {len(k['ohlc_inconsistent'])}。",
         f"- 資金費率 {q['funding']['rows']:,} 筆，間隔不規律 {len(q['funding']['irregular_intervals'])} 處。",
         f"- 第二來源（{q['second_source']['source']}）抽樣 {q['second_source']['matched']} 點，最大偏離 {100*q['second_source']['max_abs_dev']:.3f}%，超過 0.5% 的 {len(q['second_source']['over_threshold'])} 點。",
         f"- 缺口清單：{'無缺口' if not k['gaps'] else k['gaps']}。已知問題：成交量為 0 的 K 線 {k['zero_volume_bars']}。",
         "- 完整內容見 `reports/品質報告.md`。", "",
         "## 2. 防偷看檢查示範", "用兩個示範特徵各做一個「為正做多、為負做空」的探針打法（資料只到 2022 年底，不碰期末考）：", "",
         "| 特徵 | 截斷測試 | 延遲測試（原版 → 延後 1 小時的夏普值） | 打亂測試（打亂後扣成本前平均夏普值） | 被哪些檢查抓到 |", "|---|---|---|---|---|"]
    for name, r in (("乾淨特徵：過去 72 小時報酬", clean), ("假特徵：偷看下一小時報酬", leak)):
        L.append(f"| {name} | {'抓到不一致' if r['truncation']['caught'] else '完全一致'}（抽 {r['truncation']['n_tested']} 點） | "
                 f"{r['delay']['sharpe_orig']:+.2f} → {r['delay']['sharpe_delayed']:+.2f}（{'有問題' if not r['delay']['pass'] else '正常'}） | "
                 f"{r['shuffle']['mean_sharpe']:+.2f}（{'有問題' if not r['shuffle']['pass'] else '接近零，正常'}） | {'、'.join(r['caught_by']) or '無（通過）'} |")
    L += ["", "## 3. 買進持有：評分程式 vs 手算", "手算＝直接讀原始壓縮檔，用最直白的迴圈逐小時重算，不經過地基的任何程式。", "",
          "| | 評分程式 | 手算 |", "|---|---|---|",
          f"| 小時數 | {bh['hours']:,} | {hand['hours']:,} |",
          f"| 扣成本總報酬 | {100*bh['total_return']:.6f}% | {100*hand['total_return']:.6f}% |",
          f"| 夏普值 | {bh['sharpe']:.6f} | {hand['sharpe']:.6f} |",
          f"| 資金費率合計 | {100*bh['sum_funding']:.6f}% | {100*hand['sum_funding']:.6f}% |",
          f"- 另一個對照：同期間開盤價漲跌（頭尾兩個價格直接相除）＝ {100*hand['price_ratio_check']:.4f}%；"
          f"評分程式的扣成本前逐小時報酬連乘後＝ {100*(np.prod(1+pd.read_csv(out/'run1'/'買進持有_逐小時.csv')['gross'].values)-1):.4f}%。", "",
          "## 4. 可重現", f"- 同一份設定檔跑兩次，{len(fp1)} 個輸出檔的指紋{'完全相同' if ok4 else '不同'}（執行紀錄因含時間戳記不列入比對）。"]
    L += [f"  - `{n}`：{h[:16]}…" for n, h in fp1.items()]
    L += ["", "## 5. 期末考上鎖示範", "| 動作 | 結果 | 符合預期 |", "|---|---|---|"]
    L += [f"| {a} | {b} | {'✔' if c else '✘'} |" for a, b, c in lock]
    L += ["", f"**五項{'全部通過' if all([ok1, ok2, ok3, ok4, ok5]) else '未全部通過'}。**"]
    (ROOT / "reports" / "地基驗收.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if all([ok1, ok2, ok3, ok4, ok5]) else 1)


if __name__ == "__main__":
    main()
