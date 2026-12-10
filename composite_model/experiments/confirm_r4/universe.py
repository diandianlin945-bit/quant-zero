"""第 4 輪樣本幣（規格 2.3）。
- 固定名單（確認甲）：2021 年 USDT 永續成交額最高的 10 個幣（不含 BTC；第一根 K 線在 2021-07-01 之前）。只用 2021 年底以前的資料。
- 動態名單（確認乙）：沿用第 3 輪第 19 個特徵的選法（程式直接呼叫第 3 輪的函式）。
python -m experiments.confirm_r4.universe          # 決定名單並存檔
python -m experiments.confirm_r4.universe download # 下載名單所需的其他幣資料（只用 data.binance.vision，逐檔下載）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cm.store import CLEAN, read_clean
from cm.timeutil import fmt, to_ms

HERE = Path(__file__).resolve().parent
LIST = HERE / "樣本幣名單.json"
SPOT_NAME = {"1000SHIBUSDT": "SHIBUSDT"}       # 永續以 1000 顆為單位的幣，現貨代號不同


def decide():
    pq = read_clean("um_panel_1h", "quote_volume")
    pc = read_clean("um_panel_1h", "close")
    info = json.loads((CLEAN / "um_panel_1h" / "listing.json").read_text())
    ev = pq["event_time_ms"].values
    m = (ev > to_ms("2021-01-01")) & (ev <= to_ms("2022-01-01"))          # 收盤時間落在 2021 年內的 K 線
    tot = pq.loc[m].drop(columns=["event_time_ms", "available_time_ms"]).sum().sort_values(ascending=False, kind="stable")
    rank, fixed = [], []
    for s, v in tot.items():
        if v <= 0:
            continue
        ok = s != "BTCUSDT" and info[s]["first_open_ms"] < to_ms("2021-07-01")
        rank.append({"symbol": s, "turnover_2021_usdt": float(v), "first_bar": fmt(info[s]["first_open_ms"]), "eligible": bool(ok)})
        if ok and len(fixed) < 10:
            fixed.append(s)
    from experiments.sensor_r3.features import breadth
    fc = yaml.safe_load((HERE.parent / "sensor_r3" / "config.yaml").read_text())["features"]
    _, picks = breadth(pc, pq, pc["available_time_ms"].values, fc)
    picks = [p for p in picks if to_ms("2022-01-01") <= p["start_ms"] < to_ms("2025-01-01")]
    out = {"fixed": fixed, "fixed_rule": "2021-01-01～2021-12-31 USDT 永續成交額前 10 名；不含 BTC；第一根 K 線在 2021-07-01 之前",
           "ranking_2021_top20": rank[:20], "dynamic_monthly": [{"month": fmt(p["start_ms"])[:7], "symbols": p["symbols"]} for p in picks],
           "dynamic_rule": "每月第一天 00:00 UTC：上市滿 90 天、過去 30 天成交額前 30 名（含 BTC）；同第 3 輪第 19 個特徵",
           "note": "候選幣清單沿用第 3 輪（工程整理的 590 個代號，找到 393 個；未經官方清單核對）"}
    LIST.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def download():
    from cm.sources.binance_extra import download as dl
    u = json.loads(LIST.read_text())
    stat = {}
    def add(kind, s, a, b, **kw):
        r = dl(kind, s, a, b, log=False, **kw)
        for v in r.values():
            stat[(kind, v)] = stat.get((kind, v), 0) + 1
    for s in u["fixed"]:
        add("metrics_multi", s, "2021-06-01", "2024-12-31", workers=32)
        add("spot_klines_1h_multi", SPOT_NAME.get(s, s), "2021-06", "2024-12")
        add("funding_multi", s, "2021-06", "2024-12")
        print(s, flush=True)
    for mrow in u["dynamic_monthly"]:
        mon = pd.Period(mrow["month"], freq="M")
        a, b = str((mon.start_time - pd.Timedelta(days=1)).date()), str(mon.end_time.date())
        for s in mrow["symbols"]:
            add("metrics_multi", s, a, b, workers=32)
            add("funding_multi", s, str(mon), str(mon))
        print(mrow["month"], {f"{k[0]}:{k[1]}": v for k, v in stat.items()}, flush=True)
    from cm.store import log_event
    log_event("ingest", {"action": "download", "source": "data.binance.vision", "round": "confirm_r4", "files": {f"{k[0]}:{k[1]}": v for k, v in stat.items()}})


if __name__ == "__main__":
    if sys.argv[1:2] == ["download"]:
        download()
    else:
        o = decide()
        print(o["fixed"])
