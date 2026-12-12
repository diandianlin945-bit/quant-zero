"""第 6 輪：彙總深度檔（bookDepth）raw → clean（每小時一列）。不補值。只到 2024-12-31。
每筆快照：買方 / 賣方在距中間價 1%（近端）與 5%（遠端）以內的累計掛單金額（notional 欄）。
每小時 = 該小時內所有快照的平均：近端失衡、遠端失衡、近端總掛單金額；另存快照筆數。事件時間 = 可得時間 = 該小時結束。
  python -m experiments.book_r6.data
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cm.clean import _csv
from cm.sources.binance_extra import raw_dir
from cm.store import log_event, write_clean
from cm.timeutil import to_ms

HERE = Path(__file__).resolve().parent
HOUR = 3_600_000
NEAR, FAR = 1, 5


def snapshots(f):
    d = _csv(f, ["timestamp", "percentage", "depth", "notional"])
    d["percentage"] = pd.to_numeric(d["percentage"], errors="coerce")
    d["notional"] = pd.to_numeric(d["notional"], errors="coerce")
    ms = pd.to_datetime(d["timestamp"], utc=True).astype("datetime64[ms, UTC]").astype("int64")
    d = d.assign(ms=ms.values)
    levels = sorted(d["percentage"].dropna().unique().tolist())
    w = d[d["percentage"].isin([-FAR, -NEAR, NEAR, FAR])].pivot_table(index="ms", columns="percentage", values="notional", aggfunc="last")
    w = w.reindex(columns=[-FAR, -NEAR, NEAR, FAR])
    n_all = d["ms"].nunique()
    ok = w.notna().all(axis=1) & (w > 0).all(axis=1)
    w = w[ok]
    s = pd.DataFrame({"ms": w.index.values, "imb_near": ((w[-NEAR] - w[NEAR]) / (w[-NEAR] + w[NEAR])).values,
                      "imb_far": ((w[-FAR] - w[FAR]) / (w[-FAR] + w[FAR])).values, "tot_near": (w[-NEAR] + w[NEAR]).values})
    return s, levels, int(n_all - len(w))


def build(end="2025-01-01"):
    end_ms = to_ms(end)
    fs = sorted(raw_dir("book_depth", "BTCUSDT").glob("*.zip"))
    parts, lv, bad, h = [], {}, 0, hashlib.sha256()
    for f in fs:
        s, levels, nb = snapshots(f)
        parts.append(s)
        lv.setdefault(json.dumps(levels), []).append(f.name[-14:-4])
        bad += nb
        h.update(f.with_name(f.name + ".CHECKSUM").read_bytes())
    s = pd.concat(parts, ignore_index=True).drop_duplicates("ms").sort_values("ms")
    s = s[s["ms"] < end_ms]
    hr = s["ms"] // HOUR
    g = s.groupby(hr.values)
    out = pd.DataFrame({"event_time_ms": (g.size().index.values + 1) * HOUR, "available_time_ms": (g.size().index.values + 1) * HOUR,
                        "n_snap": g.size().values, "imb_near": g["imb_near"].mean().values, "imb_far": g["imb_far"].mean().values,
                        "tot_near": g["tot_near"].mean().values})
    for m, part in out.groupby(pd.to_datetime(out["event_time_ms"] - 1, unit="ms").dt.strftime("%Y-%m")):
        write_clean("book_depth_1h", "BTCUSDT", m, part.reset_index(drop=True))
    gap = np.diff(s["ms"].values) / 1000
    n = out["n_snap"].values
    all_hours = (out["event_time_ms"].max() - out["event_time_ms"].min()) // HOUR + 1
    info = {"files": len(fs), "sha256_of_checksums": h.hexdigest(), "snapshots": int(len(s)), "snapshots_dropped_incomplete": int(bad),
            "levels_seen": {k: [v[0], v[-1], len(v)] for k, v in lv.items()},
            "gap_seconds_percentiles": {str(p): float(np.percentile(gap, p)) for p in (1, 10, 25, 50, 75, 90, 99)},
            "hours_with_data": int(len(out)), "hours_in_span": int(all_hours),
            "snapshots_per_hour_percentiles": {str(p): float(np.percentile(n, p)) for p in (1, 5, 10, 25, 50, 75, 90, 99)},
            "hours_by_count": {"<60": int((n < 60).sum()), "60-95": int(((n >= 60) & (n < 96)).sum()), "96-110": int(((n >= 96) & (n < 110)).sum()),
                               ">=110": int((n >= 110).sum())},
            "first": str(pd.to_datetime(s["ms"].min(), unit="ms")), "last": str(pd.to_datetime(s["ms"].max(), unit="ms"))}
    (HERE / "資料建置紀錄.json").write_text(json.dumps(info, indent=1, sort_keys=True, ensure_ascii=False))
    log_event("ingest", {"action": "build_clean_book_depth_1h", "info": {k: info[k] for k in ("files", "snapshots", "hours_with_data")}})
    return info


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=1))
