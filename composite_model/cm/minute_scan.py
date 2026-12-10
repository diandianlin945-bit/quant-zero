"""分鐘級資料掃描：找出 1 小時 K 線看不出來的「凍結」時段，並用逐筆成交紀錄判斷是真的停止交易還是存檔破洞。
用法（在 composite_model/ 底下）：python -m cm.minute_scan BTCUSDT 2020-01 2024-12

做法：
1. 下載官方 1 分鐘 K 線月檔，找出成交筆數為 0 的連續分鐘、以及缺漏的分鐘。
2. 對每一段，下載當天的逐筆成交紀錄（aggTrades）：
   - 成交紀錄裡同樣沒有成交、而且前後價格接得上 → 真的停止交易（交易所暫停）。
   - 成交紀錄裡有成交 → K 線存檔破洞。
3. 存檔破洞影響到的每一根 1 小時 K 線，用成交紀錄重建正確的開高低收與成交量，和存檔值並列。

下載的大檔放在 data/cache/（不進版本庫，可隨時重新下載；每個檔的官方校驗碼記在報告裡）。
只掃指定的月份；本輪只掃到 2024-12（上鎖範圍內），不碰期末考期間。"""
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from cm.sources.binance_vision import _get
from cm.store import DATA, ROOT, log_event, read_clean, sha256
from cm.timeutil import to_ms

CACHE = DATA / "cache" / "minute_scan"
BASE = "https://data.binance.vision/data/futures/um"
K_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "count", "tbv", "tbqv", "ignore"]
A_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def _fetch(url, name, sums):
    p = CACHE / name
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_get(url))
    expect = _get(url + ".CHECKSUM").decode().split()[0]
    if sha256(p.read_bytes()) != expect:
        raise RuntimeError(f"官方校驗碼不符：{name}")
    sums[name] = expect
    return p


def _csv(path, cols):
    z = zipfile.ZipFile(path)
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=cols, low_memory=False)
    if not str(df.iloc[0, 0]).replace(".", "").isdigit():      # 有些月份的檔案帶表頭
        df = df.iloc[1:]
    return df


def scan(symbol, first_month, last_month):
    sums, runs, gaps, rows = {}, [], [], 0
    for m in pd.period_range(first_month, last_month, freq="M"):
        name = f"{symbol}-1m-{m}.zip"
        df = _csv(_fetch(f"{BASE}/monthly/klines/{symbol}/1m/{name}", name, sums), K_COLS)
        df = df.astype({"open_time": "int64", "close": float, "volume": float, "count": "int64"}).sort_values("open_time")
        rows += len(df)
        t, zero = df["open_time"].values, (df["count"].values == 0) | (df["volume"].values == 0)
        for g in np.flatnonzero(np.diff(t) != 60000):
            gaps.append([int(t[g]), int(t[g + 1])])
        i = 0
        while i < len(df):
            if zero[i]:
                j = i
                while j + 1 < len(df) and zero[j + 1] and t[j + 1] - t[j] == 60000:
                    j += 1
                runs.append({"start_ms": int(t[i]), "start_utc": str(pd.to_datetime(t[i], unit="ms")), "minutes": int(j - i + 1),
                             "frozen_price": float(df["close"].values[i])})
                i = j + 1
            else:
                i += 1
    tapes = {}
    kl = read_clean("klines_1h", symbol)
    kl = kl[kl["open_time_ms"] < to_ms(str((pd.Period(last_month, freq="M") + 1).start_time.date()))].set_index("open_time_ms")
    holes_hourly = []
    for r in runs:
        s = pd.Timestamp(r["start_utc"])
        e = s + pd.Timedelta(minutes=r["minutes"])
        day = s.strftime("%Y-%m-%d")
        if day not in tapes:
            name = f"{symbol}-aggTrades-{day}.zip"
            ag = _csv(_fetch(f"{BASE}/daily/aggTrades/{symbol}/{name}", name, sums), A_COLS)
            ag = ag.astype({"price": float, "quantity": float, "transact_time": "int64", "first_trade_id": "int64", "last_trade_id": "int64"})
            ag["t"] = pd.to_datetime(ag["transact_time"], unit="ms")
            ag["n"] = ag["last_trade_id"] - ag["first_trade_id"] + 1
            tapes[day] = ag
        ag = tapes[day]
        w = ag[(ag["t"] >= s) & (ag["t"] < e)]
        r["trades_on_tape"], r["volume_on_tape"] = int(w["n"].sum()), float(w["quantity"].sum())
        b, a = ag[ag["t"] < s].tail(1), ag[ag["t"] >= e].head(1)
        r["price_before"] = float(b["price"].iloc[0]) if len(b) else None
        r["price_after"] = float(a["price"].iloc[0]) if len(a) else None
        if len(w) == 0:
            r["kind"] = "真的停止交易（成交紀錄同樣沒有成交，前後價格接得上）"
            continue
        r["kind"] = "存檔破洞（當時實際有成交）"
        r["tape_low"], r["tape_high"] = float(w["price"].min()), float(w["price"].max())
        r["max_deviation_from_frozen_pct"] = float(100 * max(abs(r["tape_high"] / r["frozen_price"] - 1), abs(r["tape_low"] / r["frozen_price"] - 1)))
        h0 = (s - pd.Timedelta(minutes=1)).floor("h")          # 破洞前一分鐘所在的小時也可能被波及
        for h in pd.date_range(h0, e.floor("h") if e > e.floor("h") else e.floor("h") - pd.Timedelta(hours=1), freq="h"):
            x = ag[(ag["t"] >= h) & (ag["t"] < h + pd.Timedelta(hours=1))]
            ms = int(h.value // 10 ** 6)
            arch = kl.loc[ms] if ms in kl.index else None
            row = {"hour_open_utc": str(h),
                   "tape": {"open": float(x["price"].iloc[0]), "high": float(x["price"].max()), "low": float(x["price"].min()),
                            "close": float(x["price"].iloc[-1]), "volume": float(x["quantity"].sum()), "trades": int(x["n"].sum())}}
            if arch is not None:
                row["archive"] = {c: float(arch[c]) for c in ("open", "high", "low", "close", "volume", "trades")}
                row["close_error_pct"] = float(100 * (row["archive"]["close"] / row["tape"]["close"] - 1))
                row["open_error_pct"] = float(100 * (row["archive"]["open"] / row["tape"]["open"] - 1))
                row["volume_missing_pct"] = float(100 * (1 - row["archive"]["volume"] / row["tape"]["volume"]))
            holes_hourly.append(row)
    for r in runs:
        r.pop("start_ms")
    n_min = int((pd.Period(last_month, freq="M").end_time.ceil("min") - pd.Period(first_month, freq="M").start_time).total_seconds() // 60)
    out = {"symbol": symbol, "months": [first_month, last_month], "minute_rows": rows, "minute_rows_expected": n_min,
           "missing_minute_gaps": [[str(pd.to_datetime(a, unit="ms")), str(pd.to_datetime(b, unit="ms"))] for a, b in gaps],
           "zero_trade_runs": runs, "archive_holes_hourly_bars": holes_hourly, "source_file_sha256": sums}
    p = ROOT / "reports" / f"分鐘資料掃描_{symbol}_{first_month}_{last_month}.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log_event("ingest", {"action": "minute_scan", "symbol": symbol, "months": [first_month, last_month],
                         "zero_trade_runs": len(runs), "archive_holes": sum("破洞" in r["kind"] for r in runs)})
    return out


if __name__ == "__main__":
    o = scan(*sys.argv[1:4])
    print("分鐘筆數", o["minute_rows"], "/ 應有", o["minute_rows_expected"], "；缺漏分鐘", len(o["missing_minute_gaps"]))
    for r in o["zero_trade_runs"]:
        print(r["start_utc"], f"{r['minutes']} 分鐘", r["kind"], f"成交紀錄筆數 {r['trades_on_tape']}")
    for h in o["archive_holes_hourly_bars"]:
        print(json.dumps(h, ensure_ascii=False))
