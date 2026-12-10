"""更新資料的一鍵流程：下載 → 清理 → 品質檢查（自動）。用法： python -m cm.update BTCUSDT 2020-01 2026-11"""
import sys

from cm.sources import binance_vision
from cm import clean, minute_scan, quality, repair, second_source

if __name__ == "__main__":
    symbol, first, last = sys.argv[1], sys.argv[2], sys.argv[3]
    binance_vision.download(symbol, first, last)
    print("clean rows:", clean.build(symbol))
    second_source.build(symbol)
    sc = minute_scan.scan(symbol, first, last)          # v1.1：每次更新後做分鐘級掃描，再建立修補層
    rp = repair.build(symbol)
    print("零成交區段:", len(sc["zero_trade_runs"]), " 修補:", rp["n_repaired_bars"], "根  視為缺資料:", rp["n_treated_as_missing"], "根")
    rep = quality.run(symbol)
    print("缺漏 K 線:", rep["klines_1h"]["missing_bars"], " 重複:", rep["klines_1h"]["duplicates"])
