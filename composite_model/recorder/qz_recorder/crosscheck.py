"""Acceptance item 3: cross-check recorded order-book snapshots against another source.

What "cross-check with another source" can realistically mean for an order book:
nobody publishes free HISTORICAL order books, so the exact quantities of a past
snapshot cannot be re-fetched from anywhere. What can be checked independently:

* ``history`` mode (works for ANY past snapshot, picked at random):
    a) Binance's own 1-minute trade candle for that minute - the recorded mid price
       must lie inside [low, high] (+ one spread of tolerance);
    b) OKX's 1-minute candle of the same coin (a different exchange) - the recorded
       mid must be within a small distance (default 30 bps) of OKX's price range.
  This proves price level and timestamps are right; it does not prove quantities.
* ``live`` mode (checks quantities too, but only "now"): right after the recorder
  stores a snapshot, fetch Binance's REST order book and compare best bid/ask and
  how many of the 20 price levels coincide. The two are taken a fraction of a second
  apart, so a small difference is normal.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any

import aiohttp

from .config import Config, Paths
from .storage import iter_raw_lines, raw_files_for, safe_name
from .timeutil import iso_utc, now_ms, utc_date_str


def parse_snapshot(rec: dict) -> dict[str, Any]:
    d = json.loads(rec["raw"])
    d = d.get("data", d)
    bids = [(float(p), float(q)) for p, q in d["b"]]
    asks = [(float(p), float(q)) for p, q in d["a"]]
    return {"symbol": d["s"], "event_time_ms": int(d["E"]), "recv_time_ms": rec["recv_time_ms"],
            "last_update_id": d.get("u"), "bids": bids, "asks": asks, "best_bid": bids[0][0],
            "best_ask": asks[0][0], "mid": (bids[0][0] + asks[0][0]) / 2}


def pick_random_snapshots(raw_root: Path, n: int, rng: random.Random, symbols: list[str]) -> list[dict]:
    files = []
    for s in symbols:
        d = Path(raw_root) / "binance_orderbook" / safe_name(s)
        files += sorted(d.glob("*.jsonl")) + sorted(d.glob("*.jsonl.zst"))
    if not files:
        return []
    out = []
    for _ in range(n):
        recs = list(iter_raw_lines(rng.choice(files)))
        if recs:
            out.append(parse_snapshot(rng.choice(recs)))
    return out


def bps(a: float, b: float) -> float:
    return abs(a - b) / b * 1e4


def check_against_candle(mid: float, low: float, high: float, tol: float) -> tuple[bool, float]:
    """Is ``mid`` inside [low - tol, high + tol]? Returns (ok, distance outside the range in bps)."""
    if mid < low:
        dist = bps(mid, low)
    elif mid > high:
        dist = bps(mid, high)
    else:
        dist = 0.0
    return (low - tol <= mid <= high + tol), dist


def compare_books(recorded: dict, rest_bids: list, rest_asks: list) -> dict[str, Any]:
    rb = [float(p) for p, _ in rest_bids]
    ra = [float(p) for p, _ in rest_asks]
    rec_b = {p for p, _ in recorded["bids"]}
    rec_a = {p for p, _ in recorded["asks"]}
    rest_mid = (rb[0] + ra[0]) / 2
    return {"recorded_mid": recorded["mid"], "rest_mid": rest_mid, "mid_diff_bps": bps(recorded["mid"], rest_mid),
            "bid_levels_in_common": len(rec_b & set(rb)), "ask_levels_in_common": len(rec_a & set(ra))}


async def _get_json(session, url, params):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as r:
        text = await r.text()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} from {url}: {text[:120]}")
        return json.loads(text)


async def history_check(config: Config, n: int = 10, seed: int | None = None, okx_tolerance_bps: float = 30.0
                        ) -> dict[str, Any]:
    paths = Paths(config.data_dir)
    rng = random.Random(seed)
    snaps = pick_random_snapshots(paths.raw, n, rng, config.symbols)
    b_base = config.collector("binance_open_interest")["rest_base"].rstrip("/")
    o_base = config.collector("okx_open_interest")["rest_base"].rstrip("/")
    inst = config.collector("okx_open_interest").get("inst_ids", {})
    rows = []
    async with aiohttp.ClientSession(trust_env=True) as session:
        for s in snaps:
            minute = (s["event_time_ms"] // 60_000) * 60_000
            row = {"symbol": s["symbol"], "snapshot_utc": iso_utc(s["event_time_ms"]), "mid": s["mid"],
                   "best_bid": s["best_bid"], "best_ask": s["best_ask"]}
            spread = s["best_ask"] - s["best_bid"]
            try:
                k = await _get_json(session, f"{b_base}/fapi/v1/klines",
                                    {"symbol": s["symbol"], "interval": "1m", "startTime": str(minute), "limit": "1"})
                if not k or int(k[0][0]) != minute:
                    row["binance_candle"] = "no candle for that minute"
                else:
                    low, high = float(k[0][3]), float(k[0][2])
                    ok, dist = check_against_candle(s["mid"], low, high, max(spread, s["mid"] * 1e-4))
                    row.update(binance_low=low, binance_high=high, binance_candle="PASS" if ok else "FAIL",
                               binance_outside_bps=round(dist, 2))
            except Exception as e:  # noqa: BLE001
                row["binance_candle"] = f"error: {e}"[:120]
            try:
                c = await _get_json(session, f"{o_base}/api/v5/market/history-candles",
                                    {"instId": inst.get(s["symbol"], ""), "bar": "1m", "after": str(minute + 1),
                                     "limit": "1"})
                data = c.get("data") or []
                if not data or int(data[0][0]) != minute:
                    row["okx_candle"] = "no candle for that minute"
                else:
                    low, high = float(data[0][3]), float(data[0][2])
                    ok, dist = check_against_candle(s["mid"], low, high, s["mid"] * okx_tolerance_bps / 1e4)
                    row.update(okx_low=low, okx_high=high, okx_candle="PASS" if ok else "FAIL",
                               okx_outside_bps=round(dist, 2))
            except Exception as e:  # noqa: BLE001
                row["okx_candle"] = f"error: {e}"[:120]
            rows.append(row)
            await asyncio.sleep(0.3)
    passed = bool(rows) and all(r.get("binance_candle") == "PASS" and r.get("okx_candle") == "PASS" for r in rows)
    return {"mode": "history", "generated_ms": now_ms(), "requested": n, "checked": len(rows), "passed": passed,
            "okx_tolerance_bps": okx_tolerance_bps, "rows": rows}


def _latest_snapshot(paths: Paths, symbol: str) -> dict | None:
    files = [p for p in raw_files_for(paths.raw, "binance_orderbook", utc_date_str(now_ms()))
             if p.parent.name == safe_name(symbol) and p.name.endswith(".jsonl")]
    if not files:
        return None
    with open(files[-1], "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        lines = [ln for ln in fh.read().split(b"\n") if ln.strip()]
    for ln in reversed(lines):
        try:
            return parse_snapshot(json.loads(ln))
        except (ValueError, KeyError, IndexError):
            continue
    return None


async def live_check(config: Config, n: int = 10, max_mid_diff_bps: float = 5.0) -> dict[str, Any]:
    paths = Paths(config.data_dir)
    interval = float(config.collector("binance_orderbook").get("snapshot_interval_s", 10))
    b_base = config.collector("binance_open_interest")["rest_base"].rstrip("/")
    rows = []
    async with aiohttp.ClientSession(trust_env=True) as session:
        for i in range(n):
            symbol = config.symbols[i % len(config.symbols)]
            now_s = time.time()
            await asyncio.sleep((int(now_s / interval) + 1) * interval - now_s + min(0.5, interval / 4))
            row: dict[str, Any] = {"symbol": symbol}
            try:
                rest = await _get_json(session, f"{b_base}/fapi/v1/depth", {"symbol": symbol, "limit": "20"})
                fetched = now_ms()
                snap = _latest_snapshot(paths, symbol)
                if snap is None or fetched - snap["recv_time_ms"] > interval * 2000:
                    row["verdict"] = "no fresh recorded snapshot"
                else:
                    row.update(compare_books(snap, rest["bids"], rest["asks"]))
                    row.update(snapshot_utc=iso_utc(snap["recv_time_ms"]), rest_fetched_utc=iso_utc(fetched),
                               time_apart_ms=fetched - snap["recv_time_ms"],
                               verdict="PASS" if row["mid_diff_bps"] <= max_mid_diff_bps else "FAIL")
            except Exception as e:  # noqa: BLE001
                row["verdict"] = f"error: {e}"[:120]
            rows.append(row)
    return {"mode": "live", "generated_ms": now_ms(), "requested": n, "checked": len(rows),
            "passed": bool(rows) and all(r.get("verdict") == "PASS" for r in rows),
            "max_mid_diff_bps": max_mid_diff_bps, "rows": rows}


def render(result: dict[str, Any]) -> str:
    L = [f"# 掛單簿交叉核對（{result['mode']} 模式）", "", f"- 產生時間 (UTC)：{iso_utc(result['generated_ms'])}",
         f"- 抽查張數：{result['checked']} / {result['requested']}",
         f"- 整體結果：{'通過' if result['passed'] else '未通過（請看下表）'}", ""]
    if result["mode"] == "history":
        L += ["| 合約 | 快照時間 (UTC) | 錄到的中間價 | 幣安該分鐘 低~高 | 幣安 | OKX 該分鐘 低~高 | OKX |",
              "|---|---|---|---|---|---|---|"]
        for r in result["rows"]:
            L.append(f"| {r['symbol']} | {r['snapshot_utc']} | {r['mid']:.2f} | "
                     f"{r.get('binance_low', '-')}~{r.get('binance_high', '-')} | {r.get('binance_candle')} | "
                     f"{r.get('okx_low', '-')}~{r.get('okx_high', '-')} | {r.get('okx_candle')} |")
    else:
        L += ["| 合約 | 快照時間 (UTC) | 相隔(ms) | 錄到的中間價 | REST 中間價 | 差距(bps) | 買方相同檔數 | 賣方相同檔數 | 判定 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in result["rows"]:
            if "mid_diff_bps" not in r:
                L.append(f"| {r['symbol']} | - | - | - | - | - | - | - | {r.get('verdict')} |")
                continue
            L.append(f"| {r['symbol']} | {r['snapshot_utc']} | {r['time_apart_ms']} | {r['recorded_mid']:.2f} | "
                     f"{r['rest_mid']:.2f} | {r['mid_diff_bps']:.2f} | {r['bid_levels_in_common']}/20 | "
                     f"{r['ask_levels_in_common']}/20 | {r['verdict']} |")
    return "\n".join(L) + "\n"
