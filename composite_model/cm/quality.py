"""資料品質檢查（規格 1.3）。每次更新資料後自動跑，結果寫成報告。
缺資料不補值、不內插；缺口只列出，由下游把相依的特徵標記為不可用。"""
import json

import numpy as np
import pandas as pd

from cm.store import ROOT, CLEAN, read_clean, read_log
from cm.timeutil import HOUR_MS, fmt


def check_klines(symbol):
    k = read_clean("klines_1h", symbol)
    ot = k["open_time_ms"].values
    dup = int(pd.Series(ot).duplicated().sum())
    grid = np.arange(ot.min(), ot.max() + HOUR_MS, HOUR_MS)
    missing = np.setdiff1d(grid, ot)
    off_grid = int((ot % HOUR_MS != 0).sum())
    bad_hl = k[(k["high"] < k[["open", "close"]].max(axis=1)) | (k["low"] > k[["open", "close"]].min(axis=1))
               | (k["high"] < k["low"])]
    neg = k[(k["volume"] < 0) | (k["quote_volume"] < 0)]
    nonpos = k[(k[["open", "high", "low", "close"]] <= 0).any(axis=1)]
    zero_vol = k[k["volume"] == 0]
    gaps = []
    if len(missing):
        cut = np.flatnonzero(np.diff(missing) != HOUR_MS)
        starts = np.concatenate([[0], cut + 1])
        ends = np.concatenate([cut, [len(missing) - 1]])
        gaps = [{"from": fmt(missing[a]), "to": fmt(missing[b] + HOUR_MS), "bars": int(b - a + 1)}
                for a, b in zip(starts, ends)]
    return {"rows": int(len(k)), "first_open": fmt(ot.min()), "last_open": fmt(ot.max()),
            "expected_rows": int(len(grid)), "duplicates": dup, "off_grid": off_grid,
            "missing_bars": int(len(missing)), "gaps": gaps,
            "ohlc_inconsistent": [fmt(x) for x in bad_hl["open_time_ms"]],
            "negative_volume": [fmt(x) for x in neg["open_time_ms"]],
            "non_positive_price": [fmt(x) for x in nonpos["open_time_ms"]],
            "zero_volume_bars": [fmt(x) for x in zero_vol["open_time_ms"]],
            "available_minus_event_ms": sorted(int(x) for x in (k["available_time_ms"] - k["event_time_ms"]).unique())}


def check_funding(symbol):
    f = read_clean("funding", symbol)
    e = f["event_time_ms"].values
    d = np.diff(e)
    nominal = 8 * HOUR_MS
    irregular = [{"prev": fmt(e[i]), "next": fmt(e[i + 1]), "hours": round(float(d[i]) / HOUR_MS, 4)}
                 for i in np.flatnonzero(np.abs(d - nominal) > 60_000)]
    r = f["funding_rate"]
    med = r.median()
    mad = (r - med).abs().median()
    out = f[(r.abs() > 0.001) | ((r - med).abs() > 20 * 1.4826 * mad)]
    return {"rows": int(len(f)), "first": fmt(e.min()), "last": fmt(e.max()),
            "duplicates": int(pd.Series(e).duplicated().sum()),
            "max_offset_from_exact_8h_ms": int(np.max(np.minimum(e % nominal, nominal - e % nominal))),
            "irregular_intervals": irregular,
            "interval_hours_values": sorted(int(x) for x in f["interval_hours"].unique()),
            "outliers": [{"time": fmt(t), "rate": float(x)} for t, x in zip(out["event_time_ms"], out["funding_rate"])],
            "outlier_rule": "|費率| > 0.1% 或 偏離中位數超過 20 倍穩健標準差"}


def check_second_source(symbol, threshold=0.005):
    p = CLEAN / "second_source" / symbol
    if not p.exists():
        return {"available": False}
    s = read_clean("second_source", symbol)
    k = read_clean("klines_1h", symbol)[["event_time_ms", "close"]]
    m = s.merge(k, on="event_time_ms", how="left", suffixes=("_2nd", ""))
    m["dev"] = m["close_2nd"] / m["close"] - 1
    big = m[m["dev"].abs() > threshold]
    return {"available": True, "source": str(s["source"].iloc[0]), "samples": int(len(m)),
            "matched": int(m["close"].notna().sum()), "first": fmt(m["event_time_ms"].min()),
            "last": fmt(m["event_time_ms"].max()), "threshold": threshold,
            "median_abs_dev": float(m["dev"].abs().median()), "max_abs_dev": float(m["dev"].abs().max()),
            "over_threshold": [{"time": fmt(t), "deviation_pct": round(100 * float(d), 3)}
                               for t, d in zip(big["event_time_ms"], big["dev"])]}


def check_scan_and_repairs(symbol):
    """地基 v1.1：分鐘級掃描與修補層的摘要（只有時間與筆數，不含任何價格）。"""
    ps = ROOT / "reports" / f"分鐘資料掃描_{symbol}.json"
    pr = ROOT / "data" / "repairs" / "klines_1h" / symbol / "修補紀錄.json"
    if not (ps.exists() and pr.exists()):
        return {"available": False}
    sc, rp = json.loads(ps.read_text()), json.loads(pr.read_text())
    runs = sc["zero_trade_runs"]
    return {"available": True, "months": sc["months"], "minute_rows": sc["minute_rows"], "minute_rows_expected": sc["minute_rows_expected"],
            "missing_minute_gaps": sc["missing_minute_gaps"],
            "archive_holes": [[r["start_utc"][:16], r["end_utc"][:16], r["minutes"]] for r in runs if r["kind"] == "存檔破洞"],
            "real_halts": [[r["start_utc"][:16], r["end_utc"][:16], r["minutes"]] for r in runs if r["kind"] == "真實暫停"],
            "unclassified": [[r["start_utc"][:16], r["end_utc"][:16], r["minutes"]] for r in runs if r["kind"] == "無法分類"],
            "hourly_vs_minute_inconsistent": [x["bar_open_utc"][:16] for x in sc["hourly_vs_minute_inconsistent"]],
            "repaired_bars": [t[:16] for t in rp["repaired_bars_utc"]],
            "treated_as_missing": [m["bar_open_utc"][:16] for m in rp["treated_as_missing"]], "days_checked_with_tape": len(rp["days_checked"])}


def run(symbol="BTCUSDT"):
    rep = {"symbol": symbol, "klines_1h": check_klines(symbol), "funding": check_funding(symbol),
           "second_source": check_second_source(symbol), "scan_and_repairs": check_scan_and_repairs(symbol),
           "ingest_log_entries": len(read_log("ingest"))}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "quality.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    k, f, s = rep["klines_1h"], rep["funding"], rep["second_source"]
    ok_k = not (k["duplicates"] or k["missing_bars"] or k["off_grid"] or k["ohlc_inconsistent"]
                or k["negative_volume"] or k["non_positive_price"])
    L = [f"# 資料品質報告｜{symbol}", "", "本報告由程式自動產生（每次更新資料後重跑）。只列完整性統計，不含任何績效數字。", "",
         "## 1 小時 K 線", f"- 結論：{'✔ 無缺、無重複、價格關係正常' if ok_k else '✘ 有問題，見下'}",
         f"- 期間：{k['first_open']} ～ {k['last_open']}（開盤時間，UTC）", f"- 筆數：{k['rows']:,}（應有 {k['expected_rows']:,}）",
         f"- 重複：{k['duplicates']}；缺漏：{k['missing_bars']} 根；不在整點：{k['off_grid']}",
         f"- 最高 ≥ 開收 ≥ 最低 不成立：{len(k['ohlc_inconsistent'])} 根；成交量為負：{len(k['negative_volume'])} 根；價格 ≤ 0：{len(k['non_positive_price'])} 根",
         f"- 成交量為 0 的 K 線（僅列出，不算錯）：{len(k['zero_volume_bars'])} 根 {k['zero_volume_bars'][:10]}",
         f"- 可得時間 − 事件時間：{k['available_minus_event_ms']} 毫秒", "", "### 缺口清單"]
    L += [f"- {g['from']} ～ {g['to']}（{g['bars']} 根）" for g in k["gaps"]] or ["- （無缺口）"]
    L += ["", "## 資金費率", f"- 期間：{f['first']} ～ {f['last']}；筆數：{f['rows']:,}；重複：{f['duplicates']}",
          f"- 結算間隔（小時）：{f['interval_hours_values']}；與整 8 小時的最大時間偏差：{f['max_offset_from_exact_8h_ms']} 毫秒",
          f"- 間隔不規律：{len(f['irregular_intervals'])} 處"]
    L += [f"  - {x['prev']} → {x['next']}（{x['hours']} 小時）" for x in f["irregular_intervals"][:50]]
    L += [f"- 異常值（{f['outlier_rule']}）：{len(f['outliers'])} 筆"]
    L += [f"  - {x['time']}：{100 * x['rate']:+.4f}%" for x in f["outliers"][:80]]
    L += ["", "## 與第二來源抽樣比對"]
    if s["available"]:
        L += [f"- 第二來源：{s['source']}", f"- 抽樣點數：{s['samples']}（對得上的 {s['matched']} 點），{s['first']} ～ {s['last']}",
              f"- 偏離中位數：{100 * s['median_abs_dev']:.3f}%；最大偏離：{100 * s['max_abs_dev']:.3f}%",
              f"- 偏離超過 {100 * s['threshold']:.1f}% 的時點：{len(s['over_threshold'])} 個"]
        L += [f"  - {x['time']}：{x['deviation_pct']:+.3f}%" for x in s["over_threshold"]]
    else:
        L += ["- 尚未取得第二來源資料。"]
    v = rep["scan_and_repairs"]
    L += ["", "## 分鐘級掃描與修補（地基 v1.1）"]
    if v["available"]:
        L += [f"- 掃描範圍：{v['months'][0]} ～ {v['months'][1]}；1 分鐘資料 {v['minute_rows']:,} 筆（應有 {v['minute_rows_expected']:,}）；缺漏的分鐘區段：{len(v['missing_minute_gaps'])}",
              f"- 整分鐘沒有成交的區段：存檔破洞 {len(v['archive_holes'])} 段、真實暫停 {len(v['real_halts'])} 段、無法分類 {len(v['unclassified'])} 段",
              f"- 1 小時存檔與 1 分鐘存檔不一致的小時：{len(v['hourly_vs_minute_inconsistent'])} 個（已逐一用逐筆成交紀錄核對，共核對 {v['days_checked_with_tape']} 天）",
              f"- **修補的 1 小時 K 線：{len(v['repaired_bars'])} 根** {v['repaired_bars']}",
              f"- **視為缺資料的 1 小時 K 線：{len(v['treated_as_missing'])} 根** {v['treated_as_missing']}",
              "- 上面「1 小時 K 線」一節檢查的是存檔原樣；修補在讀取時才套上，細節見 `修補紀錄.md`。", "", "### 存檔破洞（當時實際有成交）"]
        L += [f"- {a} ～ {b}（{m} 分鐘）" for a, b, m in v["archive_holes"]] or ["- （無）"]
        L += ["", "### 真實暫停交易（K 線照用）"] + ([f"- {a} ～ {b}（{m} 分鐘）" for a, b, m in v["real_halts"]] or ["- （無）"])
    else:
        L += ["- 尚未執行分鐘級掃描。"]
    (out / "品質報告.md").write_text("\n".join(L) + "\n")
    return rep
