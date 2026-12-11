"""期末考解鎖指令（2026-12-11）：補齊期末考期間的資料。只用 data.binance.vision，逐檔下載；不輸出任何價格或報酬。
- BTC：全體帳戶多空比（每日 metrics 檔）2025-01 ～ 2026-11。K 線與資金費率地基已有（含分鐘掃描與修補）。
- 第 4 輪固定名單 10 個幣：永續 1 小時 K 線、多空比、資金費率 2025-01 ～ 2026-11。
清理後資料以「新增一個分檔」的方式接在既有表後面，既有分檔不動（已結案回合的資料終點是 2024-12-31，讀不到新分檔的內容）。
  python -m experiments.holdout_r1.data download
  python -m experiments.holdout_r1.data build
"""
import json
import sys
from pathlib import Path

import pandas as pd

from cm.clean_extra import build_metrics  # noqa: F401（BTC 的 metrics 用地基的清理函式）
from cm.sources.binance_extra import download, raw_dir
from cm.store import CLEAN, log_event, write_clean
from cm.timeutil import to_ms
from experiments.confirm_r4 import data as R4
from experiments.confirm_r4.universe import LIST

HERE = Path(__file__).resolve().parent
OLD_END = to_ms("2025-01-01") + 1          # 既有分檔的終點（事件時間 < 此值）
NEW_END = to_ms("2026-12-01") + 1          # 期末考終點 2026-11-30（最後一根 K 線的收盤 = 12-01 00:00）
PART = "holdout_2025_2026"


def fixed():
    return list(json.loads(LIST.read_text())["fixed"])


def do_download():
    stat = {}
    def add(kind, res):
        for v in res.values():
            stat[f"{kind}:{v}"] = stat.get(f"{kind}:{v}", 0) + 1
    add("metrics(BTC)", download("metrics", "BTCUSDT", "2025-01-01", "2026-11-30", workers=32, log=False))
    for s in fixed():
        add("um_klines_1h", download("um_klines_1h", s, "2025-01", "2026-11", workers=16, log=False))
        add("funding_multi", download("funding_multi", s, "2025-01", "2026-11", workers=16, log=False))
        add("metrics_multi", download("metrics_multi", s, "2025-01-01", "2026-11-30", workers=32, log=False))
        print(s, stat, flush=True)
    log_event("ingest", {"action": "download", "source": "data.binance.vision", "round": "holdout_r1", "files": stat})


def tail(df):
    return df[(df["event_time_ms"] >= OLD_END) & (df["event_time_ms"] < NEW_END)].reset_index(drop=True)


def do_build():
    info = {}
    # BTC 多空比：地基的清理函式按月分檔重建全部月份（2024-12 以前的內容不變），終點延到期末考終點
    old = {f.name: f.read_bytes() for f in sorted((CLEAN / "metrics_5m" / "BTCUSDT").glob("*.parquet"))}
    n = build_metrics("BTCUSDT", NEW_END)
    df = pd.concat([pd.read_parquet(f) for f in sorted((CLEAN / "metrics_5m" / "BTCUSDT").glob("*.parquet"))])
    changed = [k for k in old if k < "2025-01" and not pd.read_parquet(CLEAN / "metrics_5m" / "BTCUSDT" / k).equals(pd.read_parquet(__import__("io").BytesIO(old[k])))]
    info["BTCUSDT"] = {"metrics_rows_total": int(n), "metrics_rows_new": int((df["event_time_ms"] >= OLD_END).sum()), "old_months_changed": changed}
    assert not changed, changed
    for s in fixed():
        d = {}
        k = R4._kl("um_klines_1h", s, NEW_END)
        if k:
            t = tail(k[0])
            if len(t):
                write_clean("um_klines_1h_multi", s, PART, t)
            d["bars_new"] = int(len(t))
        r = R4._lsr(s, NEW_END)
        if r:
            t = tail(r[0])
            if len(t):
                write_clean("lsr_5m", s, PART, t)
            d["lsr_rows_new"] = int(len(t))
        r = R4._fund(s, NEW_END)
        if r:
            t = tail(r[0])
            if len(t):
                write_clean("funding_multi", s, PART, t)
            d["funding_rows_new"] = int(len(t))
        info[s] = d
    (HERE / "資料建置紀錄.json").write_text(json.dumps(info, indent=1, sort_keys=True, ensure_ascii=False))
    log_event("ingest", {"action": "build_clean_holdout_r1", "info": info})
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    {"download": do_download, "build": do_build}[sys.argv[1]]()
