"""第 6 輪：最佳買賣價檔（bookTicker，2023-05-16 ～ 2024-03-30）→ 每小時買賣價差。
原始檔每天約 140 MB（解開約 1 GB），共約 45 GB：逐日下載、核對官方校驗碼、算完即刪，只留每小時彙總與校驗碼清單。
每小時：所有報價更新的「(賣一 − 買一) ÷ 中間價」的平均、更新筆數、有更新的分鐘數。不讀成交價格走勢以外的東西、不輸出任何數值。
  python -m experiments.book_r6.ticker
"""
import io
import json
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cm.sources.binance_extra import ROOT_URL, _exists_or_none
from cm.store import CLEAN, DATA, log_event, sha256

HERE = Path(__file__).resolve().parent
OUT = CLEAN / "spread_1h" / "BTCUSDT"
TMP = DATA / "cache" / "bookticker_tmp"
SUMS = HERE / "bookTicker校驗碼清單.json"
HOUR = 3_600_000


def one(day):
    dst = OUT / f"{day}.parquet"
    name = f"BTCUSDT-bookTicker-{day}.zip"
    url = f"{ROOT_URL}/futures/um/daily/bookTicker/BTCUSDT/{name}"
    if dst.exists():
        return day, "cached", None
    blob = _exists_or_none(url)
    if blob is None:
        return day, "absent", None
    expect = urllib.request.urlopen(url + ".CHECKSUM", timeout=60).read().decode().split()[0]
    if sha256(blob) != expect:
        raise RuntimeError(f"官方校驗碼不符：{name}")
    z = zipfile.ZipFile(io.BytesIO(blob))
    f = z.open(z.namelist()[0])
    head = f.readline().decode()
    has_header = not head.split(",")[0].strip().isdigit()
    f = z.open(z.namelist()[0])
    cols = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]
    agg = {}
    for ch in pd.read_csv(f, header=0 if has_header else None, names=cols, usecols=["best_bid_price", "best_ask_price", "transaction_time"],
                          chunksize=4_000_000):
        b, a, t = ch["best_bid_price"].values, ch["best_ask_price"].values, ch["transaction_time"].values.astype("int64")
        ok = (a > 0) & (b > 0) & (a >= b)
        s = (a[ok] - b[ok]) / ((a[ok] + b[ok]) / 2)
        t = t[ok]
        h = t // HOUR
        for hh in np.unique(h):
            m = h == hh
            d = agg.setdefault(int(hh), [0.0, 0, set(), 0])
            d[0] += float(s[m].sum())
            d[1] += int(m.sum())
            d[2].update(np.unique(t[m] // 60_000).tolist())
        for hh in np.unique(ch["transaction_time"].values.astype("int64")[~ok] // HOUR):
            agg.setdefault(int(hh), [0.0, 0, set(), 0])[3] += int((ch["transaction_time"].values.astype("int64")[~ok] // HOUR == hh).sum())
    rows = [{"event_time_ms": (hh + 1) * HOUR, "available_time_ms": (hh + 1) * HOUR, "spread": v[0] / v[1] if v[1] else np.nan,
             "n_updates": v[1], "n_minutes": len(v[2]), "n_bad": v[3]} for hh, v in sorted(agg.items())]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(dst, compression="zstd", index=False)
    return day, "new", expect


if __name__ == "__main__":
    days = [str(d.date()) for d in pd.date_range("2023-05-16", "2024-03-30")]
    sums = json.loads(SUMS.read_text()) if SUMS.exists() else {}
    stat = {}
    with ProcessPoolExecutor(4) as ex:
        for i, (day, st, cs) in enumerate(ex.map(one, days)):
            stat[st] = stat.get(st, 0) + 1
            if cs:
                sums[day] = cs
            if i % 10 == 0:
                SUMS.write_text(json.dumps(sums, indent=0, sort_keys=True))
                print(day, stat, flush=True)
    SUMS.write_text(json.dumps(sums, indent=0, sort_keys=True))
    log_event("ingest", {"action": "bookticker_hourly_spread", "source": "data.binance.vision", "files": stat, "note": "原始檔算完即刪，只留每小時彙總與校驗碼"})
    print("done", stat)
