"""幣安官方公開資料庫（data.binance.vision）下載：USDT 永續合約 1 小時 K 線、資金費率。原始壓縮檔原樣保存。"""
import time
import urllib.request

import pandas as pd

from cm.store import RAW, raw_write_once, sha256, log_event

BASE = "https://data.binance.vision/data/futures/um/monthly"


def _get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def _one(kind, symbol, month):
    if kind == "klines_1h":
        name, url = f"{symbol}-1h-{month}.zip", f"{BASE}/klines/{symbol}/1h/{symbol}-1h-{month}.zip"
    else:
        name, url = f"{symbol}-fundingRate-{month}.zip", f"{BASE}/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
    path = RAW / "binance_um" / kind / symbol / name
    if path.exists():
        return "cached"
    blob = _get(url)
    expect = _get(url + ".CHECKSUM").decode().split()[0]
    if sha256(blob) != expect:
        raise RuntimeError(f"官方校驗碼不符：{name}")
    raw_write_once(path.with_name(name + ".CHECKSUM"), (expect + "  " + name + "\n").encode())
    return raw_write_once(path, blob)


def download(symbol, first_month, last_month):
    months = [str(p) for p in pd.period_range(first_month, last_month, freq="M")]
    for kind in ("klines_1h", "funding"):
        stat = {}
        for m in months:
            s = _one(kind, symbol, m)
            stat[s] = stat.get(s, 0) + 1
        log_event("ingest", {"action": "download", "source": "data.binance.vision", "kind": kind,
                             "symbol": symbol, "months": [first_month, last_month], "files": stat})
    return months
