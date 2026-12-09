"""更新資料的一鍵流程：下載 → 清理 → 品質檢查（自動）。用法： python -m cm.update BTCUSDT 2020-01 2026-11"""
import sys

from cm.sources import binance_vision
from cm import clean, quality, second_source

if __name__ == "__main__":
    symbol, first, last = sys.argv[1], sys.argv[2], sys.argv[3]
    binance_vision.download(symbol, first, last)
    print("clean rows:", clean.build(symbol))
    second_source.build(symbol)
    rep = quality.run(symbol)
    print("缺漏 K 線:", rep["klines_1h"]["missing_bars"], " 重複:", rep["klines_1h"]["duplicates"])
