#!/usr/bin/env python3
"""Developer tool: measure RAM/CPU and bytes-per-day against the LOCAL MOCK servers.

  python scripts/measure_mock_run.py --seconds 150 --out /tmp/measure.json

1. runs the real recorder process with PRODUCTION cadences (order book 2 msg/s per
   symbol, snapshots every 10 s, 1-minute polls ...) against the mock and samples
   its memory (VmRSS) and CPU time from /proc;
2. writes one synthetic full day per data type (payload shapes per official docs,
   synthetic values), compresses it exactly like the daily job and builds the clean
   Parquet, to get bytes/day raw, compressed and clean.

The numbers are estimates: real payload sizes and compressibility will differ.
"""
import argparse
import asyncio
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import yaml  # noqa: E402
from mock_servers import MockExchange, make_config  # noqa: E402

from qz_recorder.clean import build_clean  # noqa: E402
from qz_recorder.maintenance import compress_raw_file  # noqa: E402
from qz_recorder.storage import RawWriter  # noqa: E402

DAY0 = 1_796_774_400_000   # 2026-12-09T00:00:00Z


def _proc(pid: int) -> dict:
    out = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            out[line.split(":")[0]] = int(line.split()[1])          # kB
    st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    out["cpu_s"] = (int(st[11]) + int(st[12])) / os.sysconf("SC_CLK_TCK")
    return out


async def live_measure(seconds: float) -> dict:
    mock = await MockExchange(depth_interval_s=0.5, liq_interval_s=5.0).start()
    tmp = tempfile.mkdtemp(prefix="qz_measure_")
    cfg = make_config(mock, tmp, fast=False)
    cfg_file = Path(tmp) / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env["PYTHONPATH"] = str(ROOT)
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "qz_recorder", "run", "--config", str(cfg_file), "--duration", str(seconds),
        env=env, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    t0 = time.time()
    samples, first = [], None
    await asyncio.sleep(10)                          # let start-up settle
    first = _proc(proc.pid)
    t_first = time.time()
    last = first
    while proc.returncode is None and time.time() - t0 < seconds - 3:
        await asyncio.sleep(5)
        try:
            last = _proc(proc.pid)
            t_last = time.time()
            samples.append(last["VmRSS"])
        except (OSError, IndexError):
            break
    await proc.wait()
    await mock.stop()
    runs = [json.loads(x) for x in (Path(tmp) / "logs" / "runs.jsonl").read_text().splitlines()]
    stop = runs[-1]
    per_line = {t: stop["raw_bytes_by_type"][t] / n for t, n in stop["raw_lines_by_type"].items() if n}
    return {
        "seconds": seconds, "rss_kb_samples": samples, "rss_kb_max": max(samples), "rss_kb_peak_hwm": last["VmHWM"],
        "cpu_seconds_steady": round(last["cpu_s"] - first["cpu_s"], 3), "steady_wall_s": round(t_last - t_first, 1),
        "cpu_percent_of_one_core": round(100 * (last["cpu_s"] - first["cpu_s"]) / (t_last - t_first), 3),
        "cpu_seconds_total_incl_startup": round(last["cpu_s"], 3),
        "raw_lines_by_type": stop["raw_lines_by_type"], "avg_raw_bytes_per_line": per_line,
        "ws_messages_per_s_from_mock": 4,
    }


def synthetic_day(workdir: Path) -> dict:
    """One full day per data type -> raw bytes, zstd bytes, clean parquet bytes."""
    m = MockExchange(seed=11)
    rng = random.Random(5)
    raw_root, clean_root = workdir / "raw", workdir / "clean"
    w = RawWriter(raw_root, fsync_interval_s=3600)
    j = lambda o: json.dumps(o, separators=(",", ":"))  # noqa: E731
    date = "2026-12-09"

    def stamp(payload: dict, t: int) -> dict:      # give the synthetic day realistic, changing timestamps
        if "E" in payload:
            payload["E"], payload["T"] = t - 40, t - 45
        return payload

    for sym in ("BTCUSDT", "ETHUSDT"):
        for i in range(8640):                                          # 1 snapshot / 10 s
            t = DAY0 + i * 10_000 - rng.randint(0, 450)
            w.write("binance_orderbook", sym, t,
                    j({"stream": f"{sym.lower()}@depth20@500ms", "data": stamp(m.depth_payload(sym), t)}),
                    {"symbol": sym, "stream": f"{sym.lower()}@depth20@500ms", "snapshot_time_ms": DAY0 + i * 10_000})
        for i in range(1440):                                          # 1 / min
            t = DAY0 + i * 60_000 + rng.randint(80, 400)
            w.write("binance_open_interest", sym, t,
                    j({"openInterest": f"{rng.uniform(70000, 90000):.3f}", "symbol": sym, "time": t - 60}),
                    {"symbol": sym, "endpoint": "/fapi/v1/openInterest", "request_time_ms": t - 90})
            w.write("okx_open_interest", sym, t, j({"code": "0", "msg": "", "data": [{
                "instType": "SWAP", "instId": sym[:3] + "-USDT-SWAP", "oi": f"{rng.uniform(2e6, 3e6):.0f}",
                "oiCcy": f"{rng.uniform(20000, 30000):.2f}", "oiUsd": f"{rng.uniform(2e9, 3e9):.2f}", "ts": str(t - 70)}]}),
                {"symbol": sym, "inst_id": sym[:3] + "-USDT-SWAP", "endpoint": "/api/v5/public/open-interest",
                 "request_time_ms": t - 90})
        for rt in ("top_account", "top_position", "global_account"):   # 3 kinds, 1 / 5 min, 12 bars each
            for i in range(288):
                t = DAY0 + i * 300_000 + 30_000 + rng.randint(80, 400)
                bars = []
                for b in range(11, -1, -1):
                    ts = DAY0 + (i - b) * 300_000
                    r = random.Random(f"{rt}{sym}{ts}")
                    la = r.uniform(0.4, 0.7)
                    bars.append({"symbol": sym, "longShortRatio": f"{la / (1 - la):.4f}", "longAccount": f"{la:.4f}",
                                 "shortAccount": f"{1 - la:.4f}", "timestamp": str(ts)})
                w.write("binance_long_short_ratio", f"{rt}.{sym}", t, j(bars),
                        {"symbol": sym, "ratio_type": rt, "endpoint": "/futures/data/x", "period": "5m",
                         "request_time_ms": t - 90})
        for i in range(3000):                                          # ASSUMPTION: 3000 liquidations / symbol / day
            t = DAY0 + sorted(rng.sample(range(86_400_000), 1))[0]
            w.write("binance_liquidations", sym, DAY0 + i * 28_800,
                    j({"stream": f"{sym.lower()}@forceOrder", "data": stamp(m.force_order_payload(sym), t)}),
                    {"symbol": sym, "stream": f"{sym.lower()}@forceOrder"})
    # Hyperliquid: ASSUMPTION ~230 perps in the universe, 24 polls / day
    coins = [f"COIN{i}" for i in range(230)]
    for h in range(24):
        uni = [{"name": c, "szDecimals": 2, "maxLeverage": 20, "marginTableId": 20} for c in coins]
        ctx = [{"dayNtlVlm": f"{rng.uniform(1e5, 1e9):.4f}", "funding": f"{rng.uniform(-1e-4, 1e-4):.10f}",
                "impactPxs": [f"{rng.uniform(1, 100):.5f}", f"{rng.uniform(1, 100):.5f}"],
                "markPx": f"{rng.uniform(1, 100):.5f}", "midPx": f"{rng.uniform(1, 100):.5f}",
                "openInterest": f"{rng.uniform(1e3, 1e7):.2f}", "oraclePx": f"{rng.uniform(1, 100):.5f}",
                "premium": f"{rng.uniform(-1e-3, 1e-3):.10f}", "prevDayPx": f"{rng.uniform(1, 100):.5f}"} for _ in coins]
        w.write("hyperliquid_overview", "all", DAY0 + h * 3_600_000 + 5_300, j([{"universe": uni}, ctx]),
                {"endpoint": "/info", "request": {"type": "metaAndAssetCtxs"}, "request_time_ms": 0})
    # DefiLlama: ASSUMPTION ~320 stablecoins, on average 12 chains each, 1 poll / day
    assets = []
    for i in range(320):
        peg = "peggedUSD"
        chains = [f"Chain{rng.randint(0, 150)}" for _ in range(rng.randint(1, 24))]
        c = rng.uniform(1e5, 1e11)
        amt = lambda: {peg: rng.uniform(1e3, 1e10)}  # noqa: E731
        assets.append({"id": str(i), "name": f"Stable {i}", "symbol": f"S{i}", "gecko_id": f"stable-{i}",
                       "pegType": peg, "priceSource": "defillama", "pegMechanism": "fiat-backed",
                       "circulating": {peg: c}, "circulatingPrevDay": amt(), "circulatingPrevWeek": amt(),
                       "circulatingPrevMonth": amt(),
                       "chainCirculating": {ch: {"current": amt(), "circulatingPrevDay": amt(),
                                                 "circulatingPrevWeek": amt(), "circulatingPrevMonth": amt()}
                                            for ch in chains},
                       "chains": chains, "price": rng.uniform(0.99, 1.01)})
    w.write("stablecoin_supply", "all", DAY0 + 600_400, j({"peggedAssets": assets}),
            {"endpoint": "/stablecoins?includePrices=true", "request_time_ms": 0})
    # Announcements: 2 sources x 1440 polls; ASSUMPTION 15 new items / source / day, ~250 kB HTML page (OKX)
    # or ~8 kB JSON (Binance); list response ~6 kB, stored only when changed.
    for src, body_bytes in (("okx", 250_000), ("binance", 8_000)):
        new_at = set(rng.sample(range(1440), 15))
        for i in range(1440):
            t = DAY0 + i * 60_000 + rng.randint(80, 400)
            if i in new_at or i == 0:
                w.write("announcements", src, t, j({"code": "0", "data": [{"details": [
                    {"annType": "announcements-new-listings", "pTime": str(t - k * 3_600_000),
                     "title": f"Announcement number {i}-{k} about listing something", "url": f"https://x/help/{i}-{k}"}
                    for k in range(20)], "totalPage": "100"}]}), {"source": src, "sha256": "0" * 64, "n_items": 20},
                    kind="list")
                html = "<html><body><article><p>" + " ".join(
                    rng.choice(["trading", "perpetual", "listing", "margin", "USDT", "notice", "users", "update"])
                    + str(rng.randint(0, 999)) for _ in range(body_bytes // 11)) + "</p></article></body></html>"
                w.write("announcements", src, t + 700, html, {
                    "source": src, "id": f"{src}-{i}", "title": f"Announcement {i}", "url": f"https://x/help/{i}",
                    "claimed_publish_time_ms": t - 60_000, "first_seen_recv_time_ms": t, "prev_poll_recv_time_ms": t - 60_000,
                    "baseline": False, "detail_status": "ok", "detail_content_type": "text/html"}, kind="detail")
            else:
                w.write("announcements", src, t, "", {"source": src, "unchanged_sha256": "0" * 64}, kind="heartbeat")
    w.close()

    res = {}
    for tdir in sorted(raw_root.iterdir()):
        t = tdir.name
        files = sorted(tdir.glob("*/*.jsonl"))
        raw_bytes = sum(f.stat().st_size for f in files)
        lines = sum(f.read_bytes().count(b"\n") for f in files)
        c = build_clean(raw_root, clean_root, t, date)
        zst = sum(compress_raw_file(f, 10).stat().st_size for f in files)
        res[t] = {"lines_per_day": lines, "raw_bytes_per_day": raw_bytes, "zst_bytes_per_day": zst,
                  "clean_rows_per_day": c.get("rows"), "clean_bytes_per_day": c.get("bytes"),
                  "avg_raw_bytes_per_line": round(raw_bytes / lines, 1)}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=150)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-live", action="store_true")
    a = ap.parse_args()
    result = {}
    if not a.skip_live:
        result["live"] = asyncio.run(live_measure(a.seconds))
    with tempfile.TemporaryDirectory(prefix="qz_synth_") as d:
        t0 = time.time()
        result["synthetic_day"] = synthetic_day(Path(d))
        result["synthetic_day_build_seconds"] = round(time.time() - t0, 1)
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
