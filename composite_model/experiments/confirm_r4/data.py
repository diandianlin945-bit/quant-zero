"""第 4 輪：其他幣的 raw → clean。每個幣一張表，都有「事件時間」與「可得時間」；一律砍在資料終點（2024-12-31）以前。缺漏不補值。
- um_klines_1h_multi/<幣>：永續 1 小時 K 線（成交量為 0 的 K 線視為缺資料 → 不放進表）
- lsr_5m/<幣>：全體帳戶多空比（5 分鐘；時間戳 + 5 分鐘才可得）
- funding_multi/<幣>：資金費率（結算時點可得）
- spot_klines_1h_multi/<幣>：現貨 1 小時 K 線（成交量為 0 視為缺資料）
這些表體積大，不進版本庫；可由官方原始檔重建（原始檔的校驗碼清單有存）。
python -m experiments.confirm_r4.data
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cm.clean import _csv
from cm.clean_extra import MCOLS, METRICS_DELAY_MS, _klines
from cm.sources.binance_extra import raw_dir
from cm.store import log_event, write_clean
from cm.timeutil import to_ms
from experiments.confirm_r4.universe import LIST, SPOT_NAME

HERE = Path(__file__).resolve().parent


def symbols():
    u = json.loads(LIST.read_text())
    dyn = sorted({s for m in u["dynamic_monthly"] for s in m["symbols"]})
    return u["fixed"], dyn


def _kl(kind, s, end_ms):
    fs = sorted(raw_dir(kind, s).glob("*.zip"))
    if not fs:
        return None
    k = pd.concat([_klines(f) for f in fs], ignore_index=True)
    k = k[k["event_time_ms"] < end_ms].drop_duplicates("event_time_ms").sort_values("event_time_ms")
    n0 = len(k)
    k = k[k["volume"] > 0].reset_index(drop=True)
    return k, n0 - len(k)


def _lsr(s, end_ms):
    fs = sorted(raw_dir("metrics_multi", s).glob("*.zip"))
    if not fs:
        return None
    parts = []
    for f in fs:
        d = _csv(f, MCOLS)
        t = pd.to_datetime(d["create_time"], utc=True)
        ms = t.astype("datetime64[ms, UTC]").astype("int64").values
        parts.append(pd.DataFrame({"event_time_ms": ms, "available_time_ms": ms + METRICS_DELAY_MS,
                                   "all_acct_ratio": pd.to_numeric(d["count_long_short_ratio"], errors="coerce").values}))
    df = pd.concat(parts, ignore_index=True).sort_values("event_time_ms", kind="stable")
    df = df[df["event_time_ms"] < end_ms].drop_duplicates()
    if df["event_time_ms"].duplicated().any():
        raise RuntimeError(f"{s}：同一時間戳出現內容不同的列")
    return df.reset_index(drop=True), len(fs)


def _fund(s, end_ms):
    fs = sorted(raw_dir("funding_multi", s).glob("*.zip"))
    if not fs:
        return None
    parts = []
    for f in fs:
        d = _csv(f, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        parts.append(pd.DataFrame({"event_time_ms": d["calc_time"].astype("int64"), "available_time_ms": d["calc_time"].astype("int64"),
                                   "funding_rate": d["last_funding_rate"].astype(float)}))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("event_time_ms").sort_values("event_time_ms")
    return df[df["event_time_ms"] < end_ms].reset_index(drop=True), len(fs)


def manifest():
    """原始檔校驗碼清單（原始檔不進版本庫）。"""
    out = {}
    for kind in ("metrics_multi", "funding_multi", "spot_klines_1h_multi"):
        root = raw_dir(kind, "X").parent
        h = hashlib.sha256()
        n = 0
        per = {}
        for d in sorted(root.iterdir()):
            hh = hashlib.sha256()
            fs = sorted(d.glob("*.CHECKSUM"))
            for f in fs:
                hh.update(f.read_bytes())
            per[d.name] = {"files": len(fs), "sha256_of_checksums": hh.hexdigest()}
            h.update(hh.digest())
            n += len(fs)
        out[kind] = {"files": n, "sha256": h.hexdigest(), "per_symbol": per}
    (HERE / "原始檔校驗碼清單.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return {k: v["files"] for k, v in out.items()}


def build(end="2025-01-01"):
    end_ms = to_ms(end) + 1
    fixed, dyn = symbols()
    info = {"klines": {}, "lsr": {}, "funding": {}, "spot": {}}
    for s in sorted(set(fixed) | set(dyn)):
        if s != "BTCUSDT":                                   # BTC 用地基的（含修補）
            k, z = _kl("um_klines_1h", s, end_ms)
            write_clean("um_klines_1h_multi", s, "all", k)
            info["klines"][s] = {"bars": len(k), "zero_volume_dropped": int(z)}
            r = _lsr(s, end_ms)
            if r:
                write_clean("lsr_5m", s, "all", r[0])
                info["lsr"][s] = {"rows": len(r[0]), "files": r[1], "valid": int((r[0]["all_acct_ratio"] > 0).sum())}
            r = _fund(s, end_ms)
            if r:
                write_clean("funding_multi", s, "all", r[0])
                info["funding"][s] = {"rows": len(r[0]), "files": r[1]}
        if s in fixed:
            r = _kl("spot_klines_1h_multi", SPOT_NAME.get(s, s), end_ms)
            if r:
                write_clean("spot_klines_1h_multi", s, "all", r[0])
                info["spot"][s] = {"bars": len(r[0]), "zero_volume_dropped": int(r[1]), "spot_symbol": SPOT_NAME.get(s, s)}
    info["raw_files"] = manifest()
    (HERE / "資料建置紀錄.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    log_event("ingest", {"action": "build_clean_confirm_r4", "symbols": len(info["klines"]) + 1, "raw_files": info["raw_files"]})
    return info


if __name__ == "__main__":
    i = build()
    print({k: (len(v) if isinstance(v, dict) and k != "raw_files" else v) for k, v in i.items()})
