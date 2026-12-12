"""幣安官方公開資料庫（data.binance.vision）的其他資料：持倉量與多空比（每日 metrics 檔）、溢價指數 K 線、現貨 K 線、
其他幣的永續 K 線。原始壓縮檔原樣保存並核對官方校驗碼。只用 data.binance.vision 這一個網址（逐檔探查，不用清單功能）。"""
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from cm.sources.binance_vision import _get
from cm.store import DATA, RAW, log_event, raw_write_once, sha256

ROOT_URL = "https://data.binance.vision/data"
RAW_LARGE = DATA / "raw_large"          # 體積大的原始檔（其他幣的 K 線）：不進版本庫，另存校驗碼清單，可重新下載核對

KINDS = {
    # 種類: (網址樣板, 檔名樣板, 週期, 存放根目錄)
    "metrics": ("futures/um/daily/metrics/{s}", "{s}-metrics-{p}.zip", "D", RAW),
    "premium_1h": ("futures/um/monthly/premiumIndexKlines/{s}/1h", "{s}-1h-{p}.zip", "M", RAW),
    "premium_1m": ("futures/um/monthly/premiumIndexKlines/{s}/1m", "{s}-1m-{p}.zip", "M", RAW_LARGE),
    "spot_klines_1h": ("spot/monthly/klines/{s}/1h", "{s}-1h-{p}.zip", "M", RAW),
    "um_klines_1h": ("futures/um/monthly/klines/{s}/1h", "{s}-1h-{p}.zip", "M", RAW_LARGE),
    # 第 4 輪起：其他幣的持倉量 / 多空比、資金費率、現貨 K 線（體積大，不進版本庫，另存校驗碼清單）
    "metrics_multi": ("futures/um/daily/metrics/{s}", "{s}-metrics-{p}.zip", "D", RAW_LARGE),
    "funding_multi": ("futures/um/monthly/fundingRate/{s}", "{s}-fundingRate-{p}.zip", "M", RAW_LARGE),
    # 第 6 輪：訂單簿彙總深度（距中間價 ±1% ～ ±5% 的累計掛單量；約 30 秒一筆）
    "book_depth": ("futures/um/daily/bookDepth/{s}", "{s}-bookDepth-{p}.zip", "D", RAW_LARGE),
    "spot_klines_1h_multi": ("spot/monthly/klines/{s}/1h", "{s}-1h-{p}.zip", "M", RAW_LARGE),
}


def raw_dir(kind, symbol):
    return KINDS[kind][3] / ("binance_spot" if kind.startswith("spot") else "binance_um") / kind / symbol


def _exists_or_none(url, tries=6):
    """下載；檔案不存在（404）回傳 None。其他錯誤重試後丟出。"""
    import time
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(2 ** (i + 1))


def _one(kind, symbol, period):
    path_t, name_t, _, _ = KINDS[kind]
    name = name_t.format(s=symbol, p=period)
    path = raw_dir(kind, symbol) / name
    if path.exists():
        return period, "cached"
    url = f"{ROOT_URL}/{path_t.format(s=symbol)}/{name}"
    blob = _exists_or_none(url)
    if blob is None:
        return period, "absent"
    expect = _get(url + ".CHECKSUM").decode().split()[0]
    if sha256(blob) != expect:
        raise RuntimeError(f"官方校驗碼不符：{name}")
    raw_write_once(path.with_name(name + ".CHECKSUM"), (expect + "  " + name + "\n").encode())
    raw_write_once(path, blob)
    return period, "new"


def download(kind, symbol, first, last, workers=16, log=True):
    """first / last：日檔用 'YYYY-MM-DD'，月檔用 'YYYY-MM'。回傳 {週期: 'new' | 'cached' | 'absent'}。"""
    freq = KINDS[kind][2]
    periods = [str(p) for p in pd.period_range(first, last, freq=freq)]
    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(lambda p: _one(kind, symbol, p), periods))
    have = sorted(p for p, s in res.items() if s != "absent")
    if log:
        stat = {}
        for s in res.values():
            stat[s] = stat.get(s, 0) + 1
        log_event("ingest", {"action": "download", "source": "data.binance.vision", "kind": kind, "symbol": symbol,
                             "asked": [first, last], "have": [have[0], have[-1]] if have else None, "files": stat})
    return res
