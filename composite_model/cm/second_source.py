"""第二來源（另一家交易所的同期收盤價），用於抽樣比對（規格 1.3）。
原始檔：data/raw/second_source/<symbol>/*.json（原樣保存）；格式 {"source":..., "interval":..., "bars":[[開盤時間秒, 收盤價],...]}"""
import json

import pandas as pd

from cm.store import RAW, write_clean, log_event

INTERVAL_MS = {"1W": 7 * 86_400_000, "1D": 86_400_000, "1h": 3_600_000}


def build(symbol):
    files = sorted((RAW / "second_source" / symbol).glob("*.json"))
    if not files:
        return 0
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        step = INTERVAL_MS[d["interval"]]
        for t, c in d["bars"]:
            rows.append({"event_time_ms": int(t) * 1000 + step, "available_time_ms": int(t) * 1000 + step + 5000,
                         "close": float(c), "source": d["source"], "interval": d["interval"]})
    df = pd.DataFrame(rows).drop_duplicates("event_time_ms").sort_values("event_time_ms")
    write_clean("second_source", symbol, "all", df)
    log_event("ingest", {"action": "build_clean", "kind": "second_source", "symbol": symbol, "rows": len(df)})
    return len(df)
