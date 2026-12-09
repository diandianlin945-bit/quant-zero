"""Common collector interface.

Every source is one ``Collector`` subclass:

* ``PollingCollector``   - REST sources polled on a wall-clock aligned schedule.
* ``WebSocketCollector`` - streaming sources with auto-reconnect.

Shared behaviour (identical for all sources):

* every received message goes to the append-only raw store with our receive time;
* every outage becomes ONE entry in the gap list: ``start_ms`` = last moment the
  source was known to be good, ``end_ms`` = first moment it was good again;
* ``status()`` exposes "time of last record" for the hourly staleness check.
"""
from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from ..config import Config, Paths
from ..notifier import Notifier
from ..storage import GapLog, GapTracker, RawWriter
from ..timeutil import iso_utc, now_ms


@dataclass
class Context:
    config: Config
    paths: Paths
    raw: RawWriter
    gaps: GapLog
    notifier: Notifier
    session: aiohttp.ClientSession
    run_id: str
    stop: asyncio.Event
    started_ms: int
    prev_status: dict[str, Any] = field(default_factory=dict)
    open_gaps: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)


class HttpError(Exception):
    def __init__(self, status: int, message: str, retry_after_s: float | None = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.retry_after_s = retry_after_s


class BadPayload(Exception):
    """HTTP 200 but the body is not what the official docs describe."""


@dataclass
class HttpResult:
    status: int
    body: bytes
    recv_ms: int
    request_ms: int
    headers: dict[str, str]

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


class Collector:
    data_type: str = ""          # name of the raw/clean data type
    stage: str = "A"
    stale_basis: str = "record"   # "record": last stored record, "alive": last proof the channel works

    def __init__(self, name: str, cfg: dict[str, Any], ctx: Context):
        self.name = name
        self.cfg = cfg
        self.ctx = ctx
        self.log = logging.getLogger(f"qz_recorder.{name}")
        self.keys: list[str] = self.make_keys()
        self.trackers = {k: GapTracker(ctx.gaps, self.data_type, k) for k in self.keys}
        self.last_record_ms: dict[str, int | None] = {k: None for k in self.keys}
        self.last_alive_ms: dict[str, int | None] = {k: None for k in self.keys}
        self.rows: dict[str, int] = {k: 0 for k in self.keys}
        self.errors = 0
        self.state = "starting"
        self._restore_previous_run()

    # -- to be provided by subclasses ---------------------------------------
    def make_keys(self) -> list[str]:
        return ["all"]

    @property
    def expected_interval_s(self) -> float:
        return float(self.cfg.get("interval_s", 60))

    async def run(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- shared helpers -----------------------------------------------------
    def _restore_previous_run(self) -> None:
        """Carry over 'last record' times and log the downtime as a gap."""
        prev = (self.ctx.prev_status.get("collectors") or {}).get(self.name) or {}
        prev_alive = self.ctx.prev_status.get("updated_ms")
        now = now_ms()
        for k in self.keys:
            pk = (prev.get("keys") or {}).get(k) or {}
            last_rec, last_alive = pk.get("last_record_ms"), pk.get("last_alive_ms")
            self.last_record_ms[k] = last_rec
            leftover = self.ctx.open_gaps.get((self.data_type, k))
            if leftover:
                self.trackers[k].adopt(leftover)
                continue
            basis = last_alive if self.stale_basis == "alive" else last_rec
            if isinstance(basis, int) and now - basis > 1.5 * self.expected_interval_s * 1000:
                self.trackers[k].fail(
                    basis, f"process_restart: recorder was not running (last sign of life {iso_utc(prev_alive)})")

    def mark_alive(self, key: str | None = None, ms: int | None = None) -> None:
        ms = ms or now_ms()
        for k in ([key] if key else self.keys):
            self.last_alive_ms[k] = ms

    def record(self, key: str, recv_ms: int, raw: str | bytes, meta: dict[str, Any] | None = None,
               kind: str = "data", count: bool = True) -> None:
        self.ctx.raw.write(self.data_type, key, recv_ms, raw, meta, kind)
        self.last_record_ms[key] = recv_ms
        self.last_alive_ms[key] = recv_ms
        if count:
            self.rows[key] += 1

    def status(self) -> dict[str, Any]:
        return {
            "data_type": self.data_type,
            "stage": self.stage,
            "state": self.state,
            "expected_interval_s": self.expected_interval_s,
            "stale_basis": self.stale_basis,
            "errors": self.errors,
            "keys": {
                k: {
                    "last_record_ms": self.last_record_ms[k],
                    "last_alive_ms": self.last_alive_ms[k],
                    "rows_this_run": self.rows[k],
                    "gap_open": self.trackers[k].is_open,
                    "gaps_this_run": self.trackers[k].total,
                }
                for k in self.keys
            },
        }

    async def wait_stop(self, delay_s: float) -> bool:
        """Sleep; returns True if the recorder is shutting down."""
        if delay_s <= 0:
            return self.ctx.stop.is_set()
        try:
            await asyncio.wait_for(self.ctx.stop.wait(), timeout=delay_s)
            return True
        except asyncio.TimeoutError:
            return False

    async def http(self, method: str, url: str, *, params: dict | None = None, json_body: Any = None,
                   headers: dict | None = None, max_bytes: int | None = None) -> HttpResult:
        hcfg = self.ctx.config.section("http")
        hdrs = {"User-Agent": hcfg.get("user_agent", "composite-recorder"), "Accept": "application/json, */*"}
        hdrs.update(headers or {})
        request_ms = now_ms()
        timeout = aiohttp.ClientTimeout(total=float(hcfg.get("timeout_s", 15)))
        async with self.ctx.session.request(method, url, params=params, json=json_body, headers=hdrs,
                                            timeout=timeout) as resp:
            if max_bytes:
                chunks, size = [], 0
                async for chunk in resp.content.iter_chunked(65536):     # read to EOF, but never more than max_bytes
                    chunks.append(chunk)
                    size += len(chunk)
                    if size >= max_bytes:
                        break
                body = b"".join(chunks)[:max_bytes]
            else:
                body = await resp.read()
            recv_ms = now_ms()
            rh = {k.lower(): v for k, v in resp.headers.items()}
            if resp.status != 200:
                retry_after = None
                try:
                    retry_after = float(rh.get("retry-after", ""))
                except ValueError:
                    pass
                note = body[:200].decode("utf-8", "replace").replace("\n", " ")
                if "x-amzn-waf-action" in rh:
                    note = f"blocked by web firewall ({rh['x-amzn-waf-action']}) {note}"
                raise HttpError(resp.status, note, retry_after)
            return HttpResult(resp.status, body, recv_ms, request_ms, rh)


# ---------------------------------------------------------------------------
# REST polling
# ---------------------------------------------------------------------------

def next_tick_s(now_s: float, interval_s: float, offset_s: float = 0.0) -> float:
    """Next wall-clock aligned tick strictly after ``now_s``."""
    k = math.floor((now_s - offset_s) / interval_s) + 1
    return k * interval_s + offset_s


class PollingCollector(Collector):
    """Polls once at start, then on wall-clock aligned ticks (``interval_s`` + ``offset_s``)."""

    def __init__(self, name: str, cfg: dict[str, Any], ctx: Context):
        super().__init__(name, cfg, ctx)
        self.interval_s = float(cfg.get("interval_s", 60))
        self.offset_s = float(cfg.get("offset_s", 0)) % self.interval_s
        self._pause_until = 0.0

    async def poll_key(self, key: str) -> None:  # pragma: no cover - abstract
        """Fetch + store one key. Must raise on any failure."""
        raise NotImplementedError

    async def _poll_guarded(self, key: str) -> bool:
        if time.time() < self._pause_until:
            self.trackers[key].fail(self.last_record_ms[key] or now_ms(), "paused after rate-limit response")
            return False
        attempt_ms = now_ms()
        try:
            await self.poll_key(key)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad poll must never stop the recorder
            self.errors += 1
            if isinstance(e, HttpError) and e.status in (418, 429):
                wait = e.retry_after_s or 120.0
                self._pause_until = time.time() + wait
                self.log.warning("rate limited (HTTP %s); pausing this source for %.0fs", e.status, wait)
            reason = f"{type(e).__name__}: {e}"[:300]
            was_open = self.trackers[key].is_open
            self.trackers[key].fail(self.last_record_ms[key] or attempt_ms, reason)
            if not was_open:
                self.log.warning("%s/%s poll failed, gap opened: %s", self.name, key, reason)
            self.state = "error"
            return False
        closed = self.trackers[key].ok(self.last_alive_ms[key] or now_ms())
        if closed:
            self.log.info("%s/%s recovered; gap %s -> %s (%s)", self.name, key,
                          iso_utc(closed["start_ms"]), iso_utc(closed["end_ms"]), closed["reason"])
        self.state = "ok"
        return True

    async def run(self) -> None:
        retry = 0
        while not self.ctx.stop.is_set():
            results = await asyncio.gather(*(self._poll_guarded(k) for k in self.keys))
            now_s = time.time()
            delay = next_tick_s(now_s, self.interval_s, self.offset_s) - now_s
            if not all(results) and self.interval_s > 120:
                # slow sources (hourly / daily): do not wait a whole period after a failure
                retry += 1
                delay = min(delay, min(600.0, 15.0 * 2 ** min(retry - 1, 6)))
            else:
                retry = 0
            if await self.wait_stop(delay):
                break


# ---------------------------------------------------------------------------
# WebSocket streaming
# ---------------------------------------------------------------------------

class WebSocketCollector(Collector):
    """Streaming source with automatic reconnect (exponential back-off 1 s .. 30 s).

    ``continuous``: True if the stream sends data all the time (order book). The
    gap then ends at the first data message after reconnecting. For event streams
    that may be silent for long (liquidations) the gap ends when the connection is
    back up.
    """

    continuous = True

    def __init__(self, name: str, cfg: dict[str, Any], ctx: Context):
        super().__init__(name, cfg, ctx)
        self.heartbeat_s = float(cfg.get("heartbeat_s", 20))
        self.no_data_timeout_s = cfg.get("no_data_timeout_s")
        self.max_connection_age_s = float(cfg.get("max_connection_age_s", 82800))
        self.reconnect_min_s = float(cfg.get("reconnect_min_s", 1))
        self.reconnect_max_s = float(cfg.get("reconnect_max_s", 30))
        self.connects = 0
        self.disconnects = 0
        self._force_reconnect: str | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None

    def build_url(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    async def on_connected(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        return None

    def on_text(self, text: str, recv_ms: int) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def request_reconnect(self, reason: str) -> None:
        self._force_reconnect = reason
        if self._ws is not None and not self._ws.closed:
            asyncio.ensure_future(self._ws.close())

    def data_received(self, key: str, recv_ms: int) -> None:
        """Called by subclasses for every data message of ``key``."""
        self.last_alive_ms[key] = recv_ms
        if self.trackers[key].is_open:
            g = self.trackers[key].ok(recv_ms)
            if g:
                self.log.info("%s/%s recovered; gap %s -> %s (%.1fs, %s)", self.name, key, iso_utc(g["start_ms"]),
                              iso_utc(g["end_ms"]), (g["end_ms"] - g["start_ms"]) / 1000, g["reason"])

    def _mark_down(self, reason: str, fallback_start_ms: int) -> None:
        for k in self.keys:
            self.trackers[k].fail(self.last_alive_ms[k] or fallback_start_ms, reason)

    async def _read_loop(self, ws: aiohttp.ClientWebSocketResponse) -> str:
        connected = time.monotonic()
        timeout = float(self.no_data_timeout_s) if self.no_data_timeout_s else None
        while True:
            if self.ctx.stop.is_set():
                return "shutdown"
            if self._force_reconnect:
                reason, self._force_reconnect = self._force_reconnect, None
                return reason
            if time.monotonic() - connected > self.max_connection_age_s:
                return "planned_reconnect: connection age limit (exchange closes connections after 24 h)"
            try:
                msg = await ws.receive(timeout=timeout if timeout else 5.0)
            except asyncio.TimeoutError:
                if timeout:
                    return f"stale_stream: no message for {timeout:.0f}s"
                continue
            recv_ms = now_ms()
            if msg.type == aiohttp.WSMsgType.TEXT:
                self.on_text(msg.data, recv_ms)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                self.on_text(msg.data.decode("utf-8", "replace"), recv_ms)
            elif msg.type == aiohttp.WSMsgType.PING:
                await ws.pong(msg.data)
                self._alive_if_healthy(recv_ms)
            elif msg.type == aiohttp.WSMsgType.PONG:
                self._alive_if_healthy(recv_ms)
            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED):
                if self._force_reconnect:
                    reason, self._force_reconnect = self._force_reconnect, None
                    return reason
                return f"disconnect: connection closed (code={ws.close_code})"
            elif msg.type == aiohttp.WSMsgType.ERROR:
                return f"disconnect: websocket error ({ws.exception()!r})"

    def _alive_if_healthy(self, recv_ms: int) -> None:
        """Ping/pong proves the channel works - only meaningful for event streams."""
        if not self.continuous:
            for k in self.keys:
                if not self.trackers[k].is_open:
                    self.last_alive_ms[k] = recv_ms

    async def run(self) -> None:
        backoff = self.reconnect_min_s
        while not self.ctx.stop.is_set():
            attempt_ms = now_ms()
            reason = "disconnect"
            try:
                url = self.build_url()
                async with self.ctx.session.ws_connect(
                    url, heartbeat=self.heartbeat_s, autoping=False, max_msg_size=8 * 1024 * 1024,
                    timeout=aiohttp.ClientWSTimeout(ws_close=5.0),
                ) as ws:
                    self._ws = ws
                    self.connects += 1
                    self.state = "connected"
                    await self.on_connected(ws)
                    connected_ms = now_ms()
                    self.log.info("%s connected (%s)", self.name, url)
                    if not self.continuous:
                        for k in self.keys:
                            self.data_received(k, connected_ms)
                    backoff = self.reconnect_min_s
                    reason = await self._read_loop(ws)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                reason = f"connect_failed: {type(e).__name__}: {e}"[:300]
            finally:
                self._ws = None
            if self.ctx.stop.is_set():
                break
            self.disconnects += 1
            self.state = "reconnecting"
            first = not any(t.is_open for t in self.trackers.values())
            self._mark_down(reason, attempt_ms)
            if first:
                self.log.warning("%s down: %s - reconnecting", self.name, reason)
            delay = backoff * (0.8 + 0.4 * random.random())
            backoff = min(backoff * 2, self.reconnect_max_s)
            if await self.wait_stop(delay):
                break
