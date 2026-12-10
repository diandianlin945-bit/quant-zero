"""原始資料修補層（地基 v1.1，規格 2.2）。原始檔與清理後資料都不更動；修補寫在 data/repairs/，讀取時才套上。
用法（在 composite_model/ 底下）：python -m cm.repair BTCUSDT      （需先跑過 cm.minute_scan）

規則：
- 允許修補的唯一條件：交易所自己的逐筆成交紀錄證明該時段有正常成交，而 K 線存檔缺漏或凍結。
- 檢查範圍：分鐘掃描找到的「存檔破洞」所在的小時（前後各多看 1 分鐘）、「1 小時存檔與 1 分鐘存檔不一致」的小時，
  以及這些日子的其餘每一個小時（成交紀錄既然已經下載，就整天都核對）。
- 判定（每一根 1 小時 K 線，存檔值對上由逐筆成交重建的值）：
  - 存檔成交量比成交紀錄少超過 0.1%，或存檔成交量為 0 而成交紀錄有成交 → 存檔缺漏 → 修補。
  - 成交紀錄的成交量反而比存檔少超過 0.1% → 成交紀錄不完整，不能當依據 → 不修補，列出。
  - 其餘（成交量相符）→ 不是缺漏，不動。成交量相符而開盤價差幾個最小跳動單位的情況，是整點邊界那一筆成交
    歸屬不同造成的，不符合「存檔缺漏或凍結」的修補條件。
- 修補方式：由逐筆成交重建該小時的開高低收、成交量、成交額、成交筆數、主動買入量 / 額。修補過的 K 線帶 repaired = True。
- 無法修補的缺漏（成交紀錄取不到的凍結時段、或成交量為 0 而又不是真實暫停的 K 線）→ 視為缺資料（讀取時整根拿掉）。
- 真實暫停交易的時段：K 線照用，另列清單。
期末考保護：PRICE_GUARD 之後的修補，數值只存在資料層（patches.parquet），紀錄與報告只寫時間。"""
import json
import sys

import numpy as np
import pandas as pd

from cm.minute_scan import PRICE_GUARD_MS, load_tape
from cm.store import DATA, ROOT, log_event, read_clean
from cm.timeutil import DAY_MS, HOUR_MS, fmt

REPAIRS = DATA / "repairs"
VCOLS = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"]
VOL_TOL = 1e-3


def _bar(x):
    pq = x["price"].values * x["quantity"].values
    buy = ~x["buyer_maker"].values
    return {"open": float(x["price"].iloc[0]), "high": float(x["price"].max()), "low": float(x["price"].min()),
            "close": float(x["price"].iloc[-1]), "volume": float(x["quantity"].sum()), "quote_volume": float(pq.sum()),
            "trades": int(x["n"].sum()), "taker_buy_volume": float(x["quantity"].values[buy].sum()),
            "taker_buy_quote_volume": float(pq[buy].sum())}


def judge(arch, new):
    """回傳 'repair' / 'tape_incomplete' / 'same'。只有「存檔少了成交」才修補。"""
    short = 1 - arch["volume"] / new["volume"]
    if short > VOL_TOL:
        return "repair"
    if short < -VOL_TOL:
        return "tape_incomplete"
    return "same"


def build(symbol):
    scan = json.loads((ROOT / "reports" / f"分鐘資料掃描_{symbol}.json").read_text())
    k = read_clean("klines_1h", symbol).set_index("open_time_ms")
    in_halt = np.zeros(len(k), dtype=bool)
    halts, missing, why = [], {}, {}
    for r in scan["zero_trade_runs"]:
        s, e = r["start_ms"], r["end_ms"]
        hours = [int(h) for h in np.arange((s - 60000) // HOUR_MS * HOUR_MS, (e + 60000 - 1) // HOUR_MS * HOUR_MS + HOUR_MS, HOUR_MS) if h in k.index]
        if r["kind"] == "真實暫停":
            halts.append({"start_utc": r["start_utc"], "end_utc": r["end_utc"], "minutes": r["minutes"]})
            in_halt |= (k.index.values + HOUR_MS > s) & (k.index.values < e)
        elif r["kind"] == "無法分類":
            for h in hours:
                missing[h] = "凍結時段無法用成交紀錄分類"
        else:
            for h in hours:
                why.setdefault(h, f"存檔凍結 {r['start_utc'][:16]} ～ {r['end_utc'][11:16]}")
    for x in scan["hourly_vs_minute_inconsistent"]:
        if x["hour_ms"] in k.index:
            why.setdefault(int(x["hour_ms"]), "1 小時存檔與 1 分鐘存檔不一致")
    days = sorted({int(h) // DAY_MS * DAY_MS for h in why if h not in missing})
    patches, log_days = [], []
    for d0 in days:
        day = str(pd.to_datetime(d0, unit="ms").date())
        ag = load_tape(symbol, day)
        flagged = sorted(h for h in why if h // DAY_MS * DAY_MS == d0)
        if ag is None:
            for h in flagged:
                if float(k.loc[h, "volume"]) == 0:
                    missing[h] = "成交紀錄取不到，無法修補"
            log_days.append({"day": day, "basis": None, "note": "逐筆成交紀錄取不到", "bars": []})
            continue
        ag = ag.sort_values("transact_time", kind="stable")
        visible = d0 < PRICE_GUARD_MS
        rec = {"day": day, "basis": f"幣安官方逐筆成交紀錄 {symbol}-aggTrades-{day}.zip", "bars": [], "n_same": 0}
        for h in range(d0, d0 + DAY_MS, HOUR_MS):
            if h not in k.index:
                continue
            x = ag[(ag["transact_time"] >= h) & (ag["transact_time"] < h + HOUR_MS)]
            arch = {c: float(k.loc[h, c]) for c in VCOLS}
            if len(x) == 0:
                if arch["volume"] == 0 and not in_halt[k.index.get_loc(h)]:
                    missing[h] = "該小時成交紀錄為空，無法修補"
                continue
            new = _bar(x)
            verdict = "repair" if arch["volume"] == 0 else judge(arch, new)
            if verdict == "same":
                rec["n_same"] += 1
                if h not in why:
                    continue
            if verdict == "repair":
                patches.append({"open_time_ms": h, **{f"arch_{c}": arch[c] for c in VCOLS}, **{f"new_{c}": float(new[c]) for c in VCOLS},
                                "basis": rec["basis"]})
            row = {"bar_open_utc": fmt(h), "flagged_by": why.get(h, "同一天整天核對時發現"),
                   "result": {"repair": "修補", "same": "1 小時存檔正確，不修補", "tape_incomplete": "成交紀錄比存檔少，不能當依據，不修補"}[verdict]}
            if visible:
                row.update({"archive": arch, "rebuilt": new})
            rec["bars"].append(row)
        log_days.append(rec)
    patched = {p["open_time_ms"] for p in patches}
    for h in k.index[(k["volume"] == 0).values]:
        if h not in patched and not in_halt[k.index.get_loc(h)] and h not in missing:
            missing[int(h)] = "成交量為 0，且不是真實暫停，也無法修補"
    out = REPAIRS / "klines_1h" / symbol
    out.mkdir(parents=True, exist_ok=True)
    cols = ["open_time_ms"] + [f"arch_{c}" for c in VCOLS] + [f"new_{c}" for c in VCOLS] + ["basis"]
    pd.DataFrame(patches, columns=cols).sort_values("open_time_ms").to_parquet(out / "patches.parquet", compression="zstd", index=False)
    (out / "treat_as_missing.json").write_text(json.dumps([{"open_time_ms": int(h), "bar_open_utc": fmt(h), "reason": w}
                                                           for h, w in sorted(missing.items())], indent=1, ensure_ascii=False))
    rep = {"symbol": symbol, "rule": "地基 v1.1 規格 2.2", "n_repaired_bars": len(patches),
           "repaired_bars_utc": [fmt(h) for h in sorted(patched)], "n_treated_as_missing": len(missing),
           "treated_as_missing": [{"bar_open_utc": fmt(h), "reason": w} for h, w in sorted(missing.items())],
           "days_checked": log_days, "real_halts": halts}
    (out / "修補紀錄.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    n_pre = sum(h < PRICE_GUARD_MS for h in patched)
    L = [f"# 修補紀錄｜{symbol} 1 小時 K 線（地基 v1.1）", "",
         "本報告由程式自動產生。原始檔與清理後資料都沒有更動；修補存在 `data/repairs/`，讀取時才套上，修補過的 K 線帶 `repaired` 標記。", "",
         f"- 修補的 K 線：**{len(patches)} 根**（{scan['price_guard_utc'][:10]} 之前 {n_pre} 根、之後 {len(patches) - n_pre} 根）",
         f"- 無法修補、視為缺資料的 K 線：**{len(missing)} 根**", f"- 真實暫停交易的時段（K 線照用）：**{len(halts)} 段**",
         f"- 用逐筆成交紀錄整天核對過的日子：{len(log_days)} 天",
         f"- {scan['price_guard_utc'][:10]} 之後的 K 線只列時間與處理結果，不列任何數值（期末考保護）。", ""]
    for rec in log_days:
        L += [f"## {rec['day']}", ""]
        if rec["basis"] is None:
            L += ["- 逐筆成交紀錄取不到，無法核對。", ""]
            continue
        L += [f"- 依據：{rec['basis']}。", f"- 當天其餘 {rec['n_same'] - sum(b['result'].startswith('1 小時存檔正確') for b in rec['bars'])} 個小時，重建值與 1 小時存檔一致。", ""]
        if any("archive" in b for b in rec["bars"]):
            L += ["| K 線開盤時間 | 為什麼檢查 | 處理 | | 開 | 高 | 低 | 收 | 成交量 | 成交筆數 | 主動買入量 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in rec["bars"]:
            if "archive" in b:
                for lab, v in (("存檔", b["archive"]), ("由成交紀錄重建", b["rebuilt"])):
                    L.append(f"| {b['bar_open_utc'][:16]} | {b['flagged_by']} | {b['result']} | {lab} | {v['open']:,.1f} | {v['high']:,.1f} | {v['low']:,.1f} | {v['close']:,.1f} | "
                             f"{v['volume']:,.1f} | {int(v['trades']):,} | {v['taker_buy_volume']:,.1f} |")
            else:
                L.append(f"- {b['bar_open_utc'][:16]}：{b['result']}（{b['flagged_by']}；數值不輸出）")
        L.append("")
    L += ["## 視為缺資料的 K 線", ""] + ([f"- {m['bar_open_utc'][:16]}：{m['reason']}" for m in rep["treated_as_missing"]] or ["- （無）"])
    L += ["", "## 真實暫停交易的時段（視為真實市場狀況，K 線照用）", ""] + ([f"- {h['start_utc'][:16]} ～ {h['end_utc'][:16]}（{h['minutes']} 分鐘）" for h in halts] or ["- （無）"])
    (ROOT / "reports" / "修補紀錄.md").write_text("\n".join(L) + "\n")
    log_event("ingest", {"action": "build_repairs", "symbol": symbol, "repaired_bars": len(patches), "treated_as_missing": len(missing),
                         "real_halts": len(halts), "days_checked": len(log_days)})
    return rep


def apply(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """把修補套到清理後的 1 小時 K 線上：覆蓋修補過的欄位、加上 repaired 標記、拿掉視為缺資料的 K 線。"""
    d = REPAIRS / "klines_1h" / symbol
    out = df.copy()
    out["repaired"] = False
    if not (d / "patches.parquet").exists():
        return out
    p = pd.read_parquet(d / "patches.parquet")
    if len(p):
        pos = pd.Series(np.arange(len(out)), index=out["open_time_ms"].values)
        hit = p[p["open_time_ms"].isin(pos.index)]
        rows = pos.loc[hit["open_time_ms"].values].values
        for c in VCOLS:
            out.iloc[rows, out.columns.get_loc(c)] = hit[f"new_{c}"].values.astype(out[c].dtype)
        out.iloc[rows, out.columns.get_loc("repaired")] = True
    miss = [m["open_time_ms"] for m in json.loads((d / "treat_as_missing.json").read_text())]
    if miss:
        out = out[~out["open_time_ms"].isin(miss)]
    return out.reset_index(drop=True)


if __name__ == "__main__":
    r = build(sys.argv[1])
    print("修補", r["n_repaired_bars"], "根；視為缺資料", r["n_treated_as_missing"], "根；真實暫停", len(r["real_halts"]), "段；核對", len(r["days_checked"]), "天")
    print("修補的 K 線（時間）：", [t[:16] for t in r["repaired_bars_utc"]])
