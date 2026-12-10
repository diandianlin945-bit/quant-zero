"""第 3 輪新資料：清理 → 品質檢查 → 資料取得查證表（規格 2.2、2.8 第 1 項）。只看資料齊不齊，不看任何報酬。
用法（在 composite_model/ 底下）：python -m experiments.sensor_r3.data_check"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cm import clean_extra as CE
from cm.experiment import load_config
from cm.store import CLEAN, read_clean, read_log
from cm.timeutil import DAY_MS, HOUR_MS, fmt, to_ms

HERE = Path(__file__).resolve().parent


def runs(t, step):
    """缺口：[(缺口前最後一筆, 缺了幾筆)]"""
    d = np.diff(t) // step
    i = np.flatnonzero(d > 1)
    return [(fmt(t[k]), int(d[k] - 1)) for k in i]


def hourly_check(df, name, extra_zero=True):
    t = df["event_time_ms"].values
    g = runs(t, HOUR_MS)
    exp = int((t[-1] - t[0]) // HOUR_MS + 1)
    out = {"first": fmt(t[0] - HOUR_MS), "last": fmt(t[-1] - HOUR_MS), "rows": int(len(df)), "expected": exp, "missing": exp - int(len(df)),
           "duplicates": int(df["event_time_ms"].duplicated().sum()), "n_gaps": len(g), "longest_gap_hours": max([x[1] for x in g], default=0), "gaps": g[:40]}
    if "high" in df.columns:
        out["ohlc_violations"] = int(((df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))).sum())
        out["zero_volume_bars"] = int((df["volume"] <= 0).sum())
        out["zero_volume_times"] = [fmt(x) for x in df["event_time_ms"][df["volume"] <= 0]][:40]
    return out


def main():
    cfg = load_config(HERE / "config.yaml")
    end = to_ms(cfg["data_end"]) + 1
    info = json.loads((HERE / "候選幣清單與校驗碼.json").read_text())
    n = CE.build_all(cfg["symbol"], sorted(info["found"]), end)
    rep = {"rows_built": n, "data_end": cfg["data_end"]}
    # --- 持倉量、多空比 ---
    m = read_clean("metrics_5m", cfg["symbol"])
    t = m["event_time_ms"].values
    g = runs(t, 300_000)
    dedupe = [r for r in read_log("ingest") if r.get("action") == "dedupe"][-1]
    yr = pd.to_datetime(t, unit="ms").year
    cov = {}
    for y in sorted(set(yr)):
        mm = m[yr == y]
        days = (366 if y % 4 == 0 else 365) if y > 2020 else (to_ms("2021-01-01") - t[0]) / DAY_MS
        cov[int(y)] = {"rows_share": float(len(mm) / (288 * days)),
                       **{c: float(((mm[c] > 0) & mm[c].notna()).sum() / (288 * days)) for c in ("oi", "top_pos_ratio", "top_acct_ratio", "all_acct_ratio")}}
    blank = {}
    for c in ("oi", "top_pos_ratio", "top_acct_ratio", "all_acct_ratio"):
        bad = ~((m[c] > 0) & m[c].notna()).values
        e = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
        blank[c] = [(fmt(t[a]), fmt(t[b - 1]), int(b - a)) for a, b in zip(e[::2], e[1::2]) if b - a >= 288]      # 連續空白 ≥ 1 天
    rep["metrics_5m"] = {"first": fmt(t[0]), "last": fmt(t[-1]), "rows": int(len(m)), "expected": int((t[-1] - t[0]) // 300_000 + 1),
                         "missing": int((t[-1] - t[0]) // 300_000 + 1 - len(m)), "identical_duplicates_removed": dedupe["identical_duplicate_rows_removed"],
                         "off_grid": int((t % 300_000 != 0).sum()), "n_gaps": len(g), "longest_gap_minutes": 5 * max([x[1] for x in g], default=0),
                         "gaps_over_1h": [x for x in g if x[1] >= 12], "valid_share_by_year": cov, "blank_runs_over_1_day": blank,
                         "oi_nonpositive_rows": int((m["oi"] <= 0).sum())}
    # --- 溢價指數 ---
    p = read_clean("premium_1h", cfg["symbol"])
    rep["premium_1h"] = hourly_check(p, "premium")
    rep["premium_1h"]["partial_hours"] = [(fmt(x), int(k)) for x, k in zip(p["event_time_ms"][p["n_minutes"] < 60], p["n_minutes"][p["n_minutes"] < 60])]
    # --- 現貨 ---
    rep["spot_klines_1h"] = hourly_check(read_clean("spot_klines_1h", cfg["symbol"]), "spot")
    # --- 其他幣 ---
    lst = json.loads((CLEAN / "um_panel_1h" / "listing.json").read_text())
    pc = read_clean("um_panel_1h", "close")
    eth = lst["ETHUSDT"]
    first_year = pd.Series({s: pd.Timestamp(v["first_open_ms"], unit="ms").year for s, v in lst.items()}).value_counts().sort_index()
    rep["um_panel_1h"] = {"candidates": info["n_candidates"], "found": len(lst), "hours": int(len(pc)), "first": fmt(pc["event_time_ms"].iloc[0] - HOUR_MS), 
                          "last": fmt(pc["event_time_ms"].iloc[-1] - HOUR_MS), "symbols_first_listed_by_year": {int(k): int(v) for k, v in first_year.items()},
                          "zero_volume_bars_total": int(sum(v["zero_volume_bars"] for v in lst.values())),
                          "missing_bars_inside_total": int(sum(v["missing_bars_inside"] for v in lst.values())),
                          "ETHUSDT": eth, "ended_before_2024_12": sorted(s for s, v in lst.items() if v["last_close_ms"] < to_ms("2024-12-31"))}
    # --- 穩定幣 ---
    s = read_clean("stablecoins_1d", "ALL")
    ts = s["event_time_ms"].values
    rep["stablecoins_1d"] = {"first": fmt(ts[0]), "last": fmt(ts[-1]), "rows": int(len(s)), "missing_days": int((ts[-1] - ts[0]) // DAY_MS + 1 - len(s)),
                             "nan": int(s["usd_pegged_supply"].isna().sum()), "nonpositive": int((s["usd_pegged_supply"] <= 0).sum()),
                             "max_abs_daily_change": float(s["usd_pegged_supply"].pct_change().abs().max())}
    (HERE / "資料查證.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, sort_keys=True, default=str))
    M, P, S, U, T = rep["metrics_5m"], rep["premium_1h"], rep["spot_klines_1h"], rep["um_panel_1h"], rep["stablecoins_1d"]
    L = ["# 第 3 輪｜資料取得查證表", "",
         "由 `python -m experiments.sensor_r3.data_check` 自動產生。資料只下載、只讀到 2024-12-31。缺漏一律不補值。", "",
         "| 項目 | 來源 | 歷史起訖（本輪下載範圍） | 缺口與問題 | 是否可用 |", "|---|---|---|---|---|",
         "| 價格、成交量、主動買入量、資金費率（BTCUSDT 永續） | 幣安公開下載站（已有，地基 v1.1） | 2020-01-01 ～ 2024-12-31 | 無缺漏；3 根由逐筆成交修補（2024-10-28） | 可用 |",
         f"| 持倉量（5 分鐘） | 幣安公開下載站，合約每日 metrics 檔 | {M['first'][:10]} ～ {M['last'][:10]}（每天都有檔） | 應有 {M['expected']:,} 筆，缺 {M['missing']:,} 筆（{len(M['gaps_over_1h'])} 段超過 1 小時，最長 {M['longest_gap_minutes']} 分鐘）；"
         f"官方檔有 {M['identical_duplicates_removed']:,} 筆完全相同的重複列（已去重）；持倉量為 0 的 {M['oi_nonpositive_rows']} 筆視為缺資料 | 可用 |",
         f"| 大戶持倉多空比、大戶帳戶多空比（5 分鐘） | 同上 | 同上 | **{M['blank_runs_over_1_day']['top_pos_ratio'][0][0][:10]} ～ {M['blank_runs_over_1_day']['top_pos_ratio'][-1][1][:10]} 幾乎整段空白**"
         f"（2022 年只有 {100 * M['valid_share_by_year'][2022]['top_pos_ratio']:.0f}% 有值） | 2022 年不可用；因為排名要先累積 180 天，2023 年也不完整 |",
         f"| 全體帳戶多空比（5 分鐘） | 同上 | 同上 | {M['blank_runs_over_1_day']['all_acct_ratio'][0][0][:10]} ～ {M['blank_runs_over_1_day']['all_acct_ratio'][0][1][:10]} 空白（約 20 天） | 可用，但 2022 上半年因此排不出名次 |",
         f"| 溢價指數（1 分鐘，彙總成每小時） | 幣安公開下載站 premiumIndexKlines | {P['first'][:10]} ～ {P['last'][:10]} | 缺 {P['missing']} 個小時（{P['n_gaps']} 段，最長 {P['longest_gap_hours']} 小時）；另有 {len(P['partial_hours'])} 個小時分鐘數不足 | 可用 |",
         f"| 現貨 K 線（BTCUSDT，1 小時） | 幣安公開下載站 spot klines | {S['first'][:10]} ～ {S['last'][:10]} | 缺 {S['missing']} 個小時（{S['n_gaps']} 段，最長 {S['longest_gap_hours']} 小時）；成交量為 0 的 {S['zero_volume_bars']} 根視為缺資料 | 可用 |",
         f"| 其他幣的永續 K 線（1 小時） | 幣安公開下載站 futures/um klines | {U['first'][:10]} ～ {U['last'][:10]} | 候選 {U['candidates']} 個代號，找到 {U['found']} 個有檔案；其中 {len(U['ended_before_2024_12'])} 個在 2024 年底前已下市。"
         f"成交量為 0 的 K 線共 {U['zero_volume_bars_total']:,} 根（視為缺資料）；**候選清單是工程自己整理的，未能用官方清單核對是否完整** | 可用（有保留） |",
         f"| 穩定幣總供給（每日） | DefiLlama 公開介面（美元穩定幣合計） | {T['first'][:10]} ～ {T['last'][:10]} | 無缺日；**歷史值是 2026-12-10 下載的版本，無法證明當時看到的是同一個數字** | 可用（有保留） |",
         "", "## 細節", "",
         "### 持倉量與多空比：每年有值的比例", "", "| 年 | 持倉量 | 大戶持倉多空比 | 大戶帳戶多空比 | 全體帳戶多空比 |", "|---|---|---|---|---|"]
    for y, v in M["valid_share_by_year"].items():
        L.append(f"| {y} | {100 * v['oi']:.1f}% | {100 * v['top_pos_ratio']:.1f}% | {100 * v['top_acct_ratio']:.1f}% | {100 * v['all_acct_ratio']:.1f}% |")
    L += ["", "連續空白超過 1 天的區段：", ""]
    for c, nm in (("top_pos_ratio", "大戶持倉多空比"), ("top_acct_ratio", "大戶帳戶多空比"), ("all_acct_ratio", "全體帳戶多空比"), ("oi", "持倉量")):
        L.append(f"- {nm}：" + ("無" if not M["blank_runs_over_1_day"][c] else "；".join(f"{a[:16]} ～ {b[:16]}" for a, b, _ in M["blank_runs_over_1_day"][c])))
    L += ["", "持倉量資料超過 1 小時的缺口（缺口前最後一筆的時間，缺幾筆 5 分鐘資料）：" + "；".join(f"{a[:16]}（{k}）" for a, k in M["gaps_over_1h"]), "",
          "### 溢價指數", "", "缺的小時（缺口前最後一個小時，缺幾小時）：" + "；".join(f"{a[:16]}（{k}）" for a, k in P["gaps"]), "",
          "### 現貨 K 線", "", "缺的小時：" + "；".join(f"{a[:16]}（{k}）" for a, k in S["gaps"]), "",
          "成交量為 0：" + "、".join(x[:16] for x in S["zero_volume_times"]), "",
          "### 其他幣的永續 K 線", "",
          "各年新上市（第一根 K 線所在年份）的代號數：" + "、".join(f"{y} 年 {k} 個" for y, k in U["symbols_first_listed_by_year"].items()) + "。",
          f"ETHUSDT：{U['ETHUSDT']['bars']:,} 根，成交量為 0 的 {U['ETHUSDT']['zero_volume_bars']} 根，中間缺 {U['ETHUSDT']['missing_bars_inside']} 根。",
          "原始壓縮檔體積較大（數百 MB），沒有放進版本庫；每個檔案的官方校驗碼存在 `候選幣清單與校驗碼.json`，可重新下載核對。", "",
          "### 沒有做的檢查", "",
          "- 現貨與其他幣的 K 線沒有做分鐘級掃描與逐筆成交修補（要再下載數百個代號的分鐘資料）；只套用「成交量為 0 視為缺資料」。",
          "- 溢價指數缺的那幾天，沒有改用別的檔案補。"]
    (HERE / "資料取得查證表.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
