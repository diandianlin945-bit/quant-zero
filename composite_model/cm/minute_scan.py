"""分鐘級掃描（地基 v1.1，規格 2.4）：找出 1 小時 K 線看不出來的「存檔凍結 / 零成交」區段，
並用交易所自己的逐筆成交紀錄分類為「存檔破洞」或「真實暫停」。每次資料更新後由 cm.update 自動執行。
用法（在 composite_model/ 底下）：python -m cm.minute_scan BTCUSDT 2020-01 2026-11

做法：
1. 官方 1 分鐘 K 線月檔 → 成交筆數為 0 的連續分鐘、缺漏的分鐘；
   另把 1 分鐘加總成 1 小時，與 1 小時存檔比對，列出兩份存檔不一致的小時（抓「只少一部分成交」的破洞）。
2. 每一段下載當天（跨日則多天）的逐筆成交紀錄（aggTrades）：
   - 成交紀錄同樣沒有成交 → 真實暫停（交易所暫停交易；K 線照用，另列清單）。
   - 成交紀錄有成交 → 存檔破洞（交給 cm.repair 修補）。
   - 成交紀錄取不到 → 無法分類（該時段成交量為 0 的 K 線視為缺資料）。

期末考保護：區段起點在 PRICE_GUARD 之後的，只輸出時間、長度、分類與成交筆數，
不輸出、不列印任何價格（研究線 2026-12-10 裁定）。
下載的大檔放在 data/cache/（不進版本庫，可重新下載；每個檔的官方校驗碼記在報告裡）。"""
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from cm.sources.binance_vision import _get
from cm.store import DATA, ROOT, log_event, read_clean, sha256
from cm.timeutil import HOUR_MS, to_ms

CACHE = DATA / "cache" / "minute_scan"
BASE = "https://data.binance.vision/data/futures/um"
PRICE_GUARD_MS = to_ms("2025-01-01")        # 這之後的任何價格都不得出現在報告或畫面上
K_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "count", "tbv", "tbqv", "ignore"]
A_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def fetch(url, name, sums=None):
    p = CACHE / name
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_get(url))
    if sums is not None:
        expect = _get(url + ".CHECKSUM").decode().split()[0]
        if sha256(p.read_bytes()) != expect:
            raise RuntimeError(f"官方校驗碼不符：{name}")
        sums[name] = expect
    return p


def read_csv(path, cols):
    z = zipfile.ZipFile(path)
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=cols, low_memory=False)
    if not str(df.iloc[0, 0]).replace(".", "").isdigit():      # 有些月份的檔案帶表頭
        df = df.iloc[1:]
    return df


def load_tape(symbol, day, sums=None):
    """某一天的逐筆成交紀錄。取不到回傳 None。"""
    name = f"{symbol}-aggTrades-{day}.zip"
    try:
        ag = read_csv(fetch(f"{BASE}/daily/aggTrades/{symbol}/{name}", name, sums), A_COLS)
    except Exception:
        return None
    ag = ag.astype({"price": float, "quantity": float, "transact_time": "int64", "first_trade_id": "int64", "last_trade_id": "int64"})
    ag["n"] = ag["last_trade_id"] - ag["first_trade_id"] + 1
    ag["buyer_maker"] = ag["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"])
    return ag[["price", "quantity", "transact_time", "n", "buyer_maker"]]


def scan(symbol, first_month, last_month):
    sums, runs, gaps, rows, hourly = {}, [], [], 0, []
    for m in pd.period_range(first_month, last_month, freq="M"):
        name = f"{symbol}-1m-{m}.zip"
        df = read_csv(fetch(f"{BASE}/monthly/klines/{symbol}/1m/{name}", name, sums), K_COLS)
        df = df.astype({"open_time": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float,
                        "count": "int64"}).sort_values("open_time")
        rows += len(df)
        hourly.append(df.assign(h=df["open_time"] // HOUR_MS * HOUR_MS).groupby("h").agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")))
        t, zero = df["open_time"].values, (df["count"].values == 0) | (df["volume"].values == 0)
        for g in np.flatnonzero(np.diff(t) != 60000):
            gaps.append([int(t[g]) + 60000, int(t[g + 1])])
        i = 0
        while i < len(df):
            if zero[i]:
                j = i
                while j + 1 < len(df) and zero[j + 1] and t[j + 1] - t[j] == 60000:
                    j += 1
                if runs and runs[-1]["end_ms"] == int(t[i]):                # 跨月相連的併成一段
                    runs[-1]["end_ms"] = int(t[j]) + 60000
                else:
                    runs.append({"start_ms": int(t[i]), "end_ms": int(t[j]) + 60000, "_frozen": float(df["close"].values[i])})
                i = j + 1
            else:
                i += 1
    tapes = {}
    for r in runs:
        s, e = r["start_ms"], r["end_ms"]
        r["start_utc"], r["end_utc"] = str(pd.to_datetime(s, unit="ms")), str(pd.to_datetime(e, unit="ms"))
        r["minutes"] = int((e - s) // 60000)
        visible = s < PRICE_GUARD_MS
        frozen = r.pop("_frozen")
        days = [str(d.date()) for d in pd.date_range(pd.to_datetime(s, unit="ms").floor("D"), pd.to_datetime(e - 1, unit="ms").floor("D"))]
        parts = []
        for d in days:
            if d not in tapes:
                tapes[d] = load_tape(symbol, d, sums)
            parts.append(tapes[d])
        if any(x is None for x in parts):
            r.update({"kind": "無法分類", "kind_detail": "逐筆成交紀錄取不到", "trades_on_tape": None})
            continue
        ag = pd.concat(parts)
        w = ag[(ag["transact_time"] >= s) & (ag["transact_time"] < e)]
        r["trades_on_tape"] = int(w["n"].sum())
        if len(w) == 0:
            r.update({"kind": "真實暫停", "kind_detail": "逐筆成交紀錄同樣沒有成交"})
        else:
            r.update({"kind": "存檔破洞", "kind_detail": "逐筆成交紀錄顯示當時有成交"})
        if visible:
            b, a = ag[ag["transact_time"] < s].tail(1), ag[ag["transact_time"] >= e].head(1)
            r["frozen_price"] = frozen
            r["price_before"] = float(b["price"].iloc[0]) if len(b) else None
            r["price_after"] = float(a["price"].iloc[0]) if len(a) else None
            if len(w):
                r["tape_low"], r["tape_high"] = float(w["price"].min()), float(w["price"].max())
        else:
            r["prices"] = "不輸出（期末考保護）"
    # 第二種偵測：1 小時存檔與「1 分鐘存檔加總」不一致的小時（抓得到只少一部分成交的破洞）
    k1 = read_clean("klines_1h", symbol).set_index("open_time_ms")
    j = pd.concat(hourly).join(k1[["open", "high", "low", "close", "volume"]], rsuffix="_1h", how="inner")
    dp = np.max([np.abs(j[c] / j[c + "_1h"] - 1).values for c in ("open", "high", "low", "close")], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dv = np.abs(j["volume"].values - j["volume_1h"].values) / j["volume_1h"].values
    badm = (dp > 1e-9) | (dv > 1e-3) | (j["volume_1h"].values == 0)
    incons = []
    for h, a, b in zip(j.index.values[badm], dp[badm], dv[badm]):
        row = {"hour_ms": int(h), "bar_open_utc": str(pd.to_datetime(int(h), unit="ms"))}
        if h < PRICE_GUARD_MS:
            row.update({"max_price_diff_pct": float(100 * a), "volume_diff_pct": float(100 * b) if np.isfinite(b) else None})
        incons.append(row)
    n_min = int((pd.Period(last_month, freq="M").end_time.ceil("min") - pd.Period(first_month, freq="M").start_time).total_seconds() // 60)
    out = {"symbol": symbol, "months": [first_month, last_month], "price_guard_utc": str(pd.to_datetime(PRICE_GUARD_MS, unit="ms")),
           "minute_rows": rows, "minute_rows_expected": n_min,
           "missing_minute_gaps": [[str(pd.to_datetime(a, unit="ms")), str(pd.to_datetime(b, unit="ms"))] for a, b in gaps],
           "zero_trade_runs": runs, "hourly_vs_minute_inconsistent": incons, "source_file_sha256": sums}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"分鐘資料掃描_{symbol}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log_event("ingest", {"action": "minute_scan", "symbol": symbol, "months": [first_month, last_month], "zero_trade_runs": len(runs),
                         "archive_holes": sum(r["kind"] == "存檔破洞" for r in runs), "real_halts": sum(r["kind"] == "真實暫停" for r in runs),
                         "unclassified": sum(r["kind"] == "無法分類" for r in runs), "missing_minute_gaps": len(gaps),
                         "hourly_vs_minute_inconsistent": len(incons)})
    return out


if __name__ == "__main__":
    o = scan(*sys.argv[1:4])
    print("分鐘筆數", o["minute_rows"], "/ 應有", o["minute_rows_expected"], "；缺漏分鐘區段", len(o["missing_minute_gaps"]))
    for r in o["zero_trade_runs"]:                              # 只印時間與分類，不印價格
        print(r["start_utc"], f"{r['minutes']} 分鐘", r["kind"], f"成交紀錄筆數 {r['trades_on_tape']}")
    print("1 小時存檔與 1 分鐘存檔不一致的小時：", [x["bar_open_utc"][:16] for x in o["hourly_vs_minute_inconsistent"]])
