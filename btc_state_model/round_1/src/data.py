"""資料下載與讀取。來源：幣安官方公開資料庫 data.binance.vision（USDT 永續合約）。"""
import hashlib
import io
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from config import (DATA_DIR, RAW_DIR, SYMBOL, FIRST_MONTH, LAST_MONTH, DATA_START, DATA_END)

BASE = "https://data.binance.vision/data/futures/um/monthly"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def _fetch(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def _download(kind, month):
    if kind == "klines":
        name = f"{SYMBOL}-1h-{month}.zip"
        url = f"{BASE}/klines/{SYMBOL}/1h/{name}"
    else:
        name = f"{SYMBOL}-fundingRate-{month}.zip"
        url = f"{BASE}/fundingRate/{SYMBOL}/{name}"
    path = RAW_DIR / name
    if not path.exists():
        blob = _fetch(url)
        expect = _fetch(url + ".CHECKSUM").decode().split()[0]
        got = hashlib.sha256(blob).hexdigest()
        if got != expect:
            raise RuntimeError(f"checksum mismatch: {name}")
        path.write_bytes(blob)
    return path


def _read_zip_csv(path, cols=None):
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0]).decode()
    has_header = not raw[:1].isdigit()
    return pd.read_csv(io.StringIO(raw), header=0 if has_header else None,
                       names=None if has_header else cols)


def download_all():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    months = [str(p) for p in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")]
    kl, fr = [], []
    for m in months:
        k = _read_zip_csv(_download("klines", m), KLINE_COLS)
        k.columns = KLINE_COLS[:len(k.columns)]
        kl.append(k[["open_time", "open", "high", "low", "close", "volume", "quote_volume"]])
        f = _read_zip_csv(_download("funding", m), ["calc_time", "funding_interval_hours", "last_funding_rate"])
        fr.append(f)
    k = pd.concat(kl, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
    f = pd.concat(fr, ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")
    k.to_csv(DATA_DIR / "btcusdt_perp_1h.csv.gz", index=False)
    f.to_csv(DATA_DIR / "btcusdt_perp_funding.csv.gz", index=False)
    print(f"klines rows={len(k)}  funding rows={len(f)}")


def load(cutoff=None):
    """回傳以「收盤時刻」為索引的完整每小時表。
    cutoff：只保留收盤時刻 <= cutoff 的資料（開發階段用來把期末考資料擋在外面）。
    欄位：close, volume, ret（該根 K 線的簡單報酬）, logret, fund（在該時刻結算的資金費率，沒有則 0）。
    """
    k = pd.read_csv(DATA_DIR / "btcusdt_perp_1h.csv.gz")
    f = pd.read_csv(DATA_DIR / "btcusdt_perp_funding.csv.gz")
    k["t"] = pd.to_datetime(k["open_time"], unit="ms") + pd.Timedelta(hours=1)
    f["t"] = pd.to_datetime(f["calc_time"], unit="ms").dt.round("h")
    if cutoff is not None:
        cutoff = pd.Timestamp(cutoff)
        k = k[k["t"] <= cutoff]
        f = f[f["t"] <= cutoff]
    end = pd.Timestamp(DATA_END) if cutoff is None else cutoff
    idx = pd.date_range(DATA_START, end, freq="h")
    k = k.set_index("t")[["close", "volume"]].reindex(idx)
    n_missing = int(k["close"].isna().sum())
    k["missing"] = k["close"].isna()
    k["close"] = k["close"].ffill()
    k["volume"] = k["volume"].fillna(0.0)
    k["ret"] = k["close"].pct_change()
    k["logret"] = np.log(k["close"]).diff()
    fs = f.groupby("t")["last_funding_rate"].sum()
    k["fund"] = fs.reindex(idx).fillna(0.0)
    k["fund_print"] = fs.reindex(idx)       # 有結算才有值，其餘為空
    k.attrs["n_missing_bars"] = n_missing
    k.attrs["n_funding"] = int(k["fund_print"].notna().sum())
    return k


if __name__ == "__main__":
    download_all()
