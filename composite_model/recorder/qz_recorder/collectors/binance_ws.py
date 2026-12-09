"""Binance USD-M futures public WebSocket collectors (no account, no API key).

URL layout since the 2026 WebSocket upgrade (legacy ``/ws`` and ``/stream`` roots
were decommissioned on 2026-04-23):

* order book streams  -> ``wss://fstream.binance.com/public/stream?streams=...``
* liquidation streams -> ``wss://fstream.binance.com/market/stream?streams=...``

Combined-stream messages look like ``{"stream": "btcusdt@depth20@500ms", "data": {...}}``.
"""
from __future__ import annotations

import asyncio
import json
import time

from ..timeutil import now_ms
from .base import WebSocketCollector, next_tick_s


def _symbol_of(stream_name: str) -> str:
    return stream_name.split("@", 1)[0].upper()


class BinanceOrderBookCollector(WebSocketCollector):
    """Top-20 order book: keep the latest book from the stream, persist one snapshot every 10 s.

    The partial-depth stream ``<symbol>@depth20@500ms`` already carries the complete
    top-20 book in every message, so "maintaining the book" means: always hold the
    newest message per symbol. Every ``snapshot_interval_s`` (wall-clock aligned) the
    newest message is written to raw, verbatim, with the time WE received it.
    A snapshot is skipped (never invented) if the newest message is older than
    ``max_book_age_s``.
    """

    data_type = "binance_orderbook"
    continuous = True

    def __init__(self, name, cfg, ctx):
        super().__init__(name, cfg, ctx)
        self.snapshot_interval_s = float(cfg.get("snapshot_interval_s", 10))
        self.max_book_age_ms = int(float(cfg.get("max_book_age_s", 3)) * 1000)
        self._latest: dict[str, tuple[int, str]] = {}
        self._written_recv: dict[str, int] = {}
        self.skipped_snapshots = 0
        self.messages = 0
        self._connected_at_ms = now_ms()

    async def on_connected(self, ws) -> None:
        self._connected_at_ms = now_ms()

    def make_keys(self):
        return self.ctx.config.symbols

    @property
    def expected_interval_s(self) -> float:
        return float(self.cfg.get("snapshot_interval_s", 10))

    def build_url(self) -> str:
        streams = "/".join(f"{s.lower()}{self.cfg['stream_suffix']}" for s in self.keys)
        return f"{self.cfg['ws_base'].rstrip('/')}/stream?streams={streams}"

    def on_text(self, text: str, recv_ms: int) -> None:
        try:
            msg = json.loads(text)
            symbol = _symbol_of(msg["stream"])
        except (ValueError, KeyError, TypeError, AttributeError):
            self.log.debug("ignored non-stream message: %.120s", text)
            return
        if symbol not in self.trackers:
            return
        self.messages += 1
        self._latest[symbol] = (recv_ms, text)
        self.data_received(symbol, recv_ms)

    async def _snapshot_loop(self) -> None:
        stream_names = {s: f"{s.lower()}{self.cfg['stream_suffix']}" for s in self.keys}
        while not self.ctx.stop.is_set():
            now_s = time.time()
            tick_s = next_tick_s(now_s, self.snapshot_interval_s)
            if await self.wait_stop(tick_s - now_s):
                return
            tick_ms = int(round(tick_s * 1000))
            now = now_ms()
            for symbol in self.keys:
                latest = self._latest.get(symbol)
                if latest is None or now - latest[0] > self.max_book_age_ms \
                        or latest[0] == self._written_recv.get(symbol):
                    self.skipped_snapshots += 1
                    continue
                recv_ms, text = latest
                self.record(symbol, recv_ms, text, {
                    "symbol": symbol, "stream": stream_names[symbol], "snapshot_time_ms": tick_ms,
                })
                self._written_recv[symbol] = recv_ms
            # one symbol silent while the connection looks fine -> reconnect
            if self.no_data_timeout_s and self.state == "connected":
                limit = float(self.no_data_timeout_s) * 1000
                for symbol in self.keys:
                    since = max(self.last_alive_ms.get(symbol) or 0, self._connected_at_ms)
                    if now - since > limit:
                        self.request_reconnect(f"stale_stream: {symbol} silent for {(now - since) / 1000:.0f}s")
                        break

    async def run(self) -> None:
        snap = asyncio.ensure_future(self._snapshot_loop())
        try:
            await super().run()
        finally:
            snap.cancel()
            await asyncio.gather(snap, return_exceptions=True)

    def status(self):
        st = super().status()
        st.update(messages=self.messages, skipped_snapshots=self.skipped_snapshots,
                  connects=self.connects, disconnects=self.disconnects)
        return st


class BinanceLiquidationCollector(WebSocketCollector):
    """Forced (liquidation) orders, ``<symbol>@forceOrder``. Every message is stored.

    KNOWN INCOMPLETE (per Binance docs): for each symbol only the latest liquidation
    within each 1000 ms window is pushed. Recorded anyway, as the spec asks.

    Liquidations can be absent for hours, so "time since last record" cannot prove
    the stream is healthy. The staleness check therefore uses the last WebSocket
    ping/pong (``stale_basis = "alive"``), plus a separate "quiet for max_quiet_s" alert.
    """

    data_type = "binance_liquidations"
    continuous = False
    stale_basis = "alive"

    def make_keys(self):
        return self.ctx.config.symbols

    @property
    def expected_interval_s(self) -> float:
        return float(self.cfg.get("alive_interval_s", 60))

    def build_url(self) -> str:
        streams = "/".join(f"{s.lower()}{self.cfg['stream_suffix']}" for s in self.keys)
        return f"{self.cfg['ws_base'].rstrip('/')}/stream?streams={streams}"

    def on_text(self, text: str, recv_ms: int) -> None:
        try:
            msg = json.loads(text)
            data = msg.get("data", msg)
            symbol = str(data["o"]["s"]).upper()
        except (ValueError, KeyError, TypeError, AttributeError):
            self.log.debug("ignored non-liquidation message: %.120s", text)
            return
        if symbol not in self.trackers:
            return
        self.record(symbol, recv_ms, text, {"symbol": symbol, "stream": msg.get("stream")})

    def status(self):
        st = super().status()
        st.update(connects=self.connects, disconnects=self.disconnects,
                  max_quiet_s=float(self.cfg.get("max_quiet_s", 86400)))
        return st
