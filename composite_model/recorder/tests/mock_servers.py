"""Local mock of every A-stage source (WebSocket + HTTP), for tests without internet.

Payload SHAPES follow the official documentation of each source (see 查證報告.md);
the VALUES are synthetic. One aiohttp server on 127.0.0.1 plays all the hosts:

* Binance futures WS   ``/public/stream?streams=..@depth20@500ms``, ``/market/stream?streams=..@forceOrder``
* Binance futures REST ``/fapi/v1/openInterest``, ``/futures/data/*``, ``/fapi/v1/depth``, ``/fapi/v1/klines``
* OKX REST             ``/api/v5/public/open-interest``, ``/api/v5/support/announcements``, ``/help/<slug>``,
                       ``/api/v5/market/history-candles``
* Binance web (unofficial) ``/bapi/apex/v1/public/apex/cms/article/list/query`` and ``.../detail/query``
* DefiLlama            ``/stablecoins``
* Hyperliquid          ``POST /info``

Fault injection: ``outage(seconds)`` (drop every connection and refuse new ones),
``http_fail`` (set of path prefixes answering 500), ``binance_waf`` (firewall challenge).
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections import Counter

from aiohttp import WSMsgType, web


def now_ms() -> int:
    return time.time_ns() // 1_000_000


PRICES = {"BTCUSDT": (100_000.0, 0.1, 1), "ETHUSDT": (3_500.0, 0.01, 2)}


class MockExchange:
    def __init__(self, depth_interval_s: float = 0.5, liq_interval_s: float = 0.7, seed: int = 7):
        self.depth_interval_s = depth_interval_s
        self.liq_interval_s = liq_interval_s
        self.rng = random.Random(seed)
        self.price = {s: p[0] for s, p in PRICES.items()}
        self.update_id = 1_000_000
        self.down_until = 0.0
        self.outages: list[tuple[int, int]] = []
        self.http_fail: set[str] = set()
        self.binance_waf = False
        self.blackhole_market = False   # new /market connections never answer pings (dead network path)
        self.minute_range: dict = {}
        self.candle_bias = 1.0          # != 1 makes the candle endpoints disagree with the stream (negative tests)
        self.mute_public = False        # connection stays open but depth messages stop (silent stream)
        self.requests: Counter = Counter()
        self.ws_connections = 0
        self.sent_texts: list[str] = []          # last raw texts sent, for exactness tests
        self._ws: set[web.WebSocketResponse] = set()
        self._runner: web.AppRunner | None = None
        self.port = 0
        self.okx_announcements: list[dict] = []
        self.binance_articles: list[dict] = []
        self._ann_seq = 0
        for i in range(3):
            self.add_okx_announcement(f"OKX to list perpetual futures #{i}")
            self.add_binance_article(f"Binance Will Launch Something #{i}")

    # -- lifecycle -----------------------------------------------------------
    @property
    def http_base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_base(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def start(self) -> "MockExchange":
        app = web.Application(middlewares=[self._middleware])
        r = app.router
        r.add_get("/public/stream", self.h_ws)
        r.add_get("/market/stream", self.h_ws)
        r.add_get("/fapi/v1/openInterest", self.h_binance_oi)
        for p in ("topLongShortAccountRatio", "topLongShortPositionRatio", "globalLongShortAccountRatio"):
            r.add_get(f"/futures/data/{p}", self.h_ls_ratio)
        r.add_get("/fapi/v1/depth", self.h_depth)
        r.add_get("/fapi/v1/time", self.h_time)
        r.add_get("/fapi/v1/klines", self.h_klines)
        r.add_get("/api/v5/public/open-interest", self.h_okx_oi)
        r.add_get("/api/v5/support/announcements", self.h_okx_ann)
        r.add_get("/api/v5/market/history-candles", self.h_okx_candles)
        r.add_get("/help/{slug}", self.h_okx_help)
        r.add_get("/bapi/apex/v1/public/apex/cms/article/list/query", self.h_bn_list)
        r.add_get("/bapi/apex/v1/public/apex/cms/article/detail/query", self.h_bn_detail)
        r.add_get("/stablecoins", self.h_stablecoins)
        r.add_post("/info", self.h_hyperliquid)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        for ws in list(self._ws):
            await ws.close()
        if self._runner:
            await self._runner.cleanup()

    # -- fault injection -------------------------------------------------------
    @property
    def is_down(self) -> bool:
        return time.monotonic() < self.down_until

    async def outage(self, seconds: float) -> tuple[int, int]:
        """Cut everything for ``seconds``: returns (start_ms, end_ms) of the outage."""
        start = now_ms()
        self.down_until = time.monotonic() + seconds
        for ws in list(self._ws):
            if ws._req is not None and ws._req.transport is not None:
                ws._req.transport.abort()          # hard drop, like a cut network cable
        await asyncio.sleep(seconds)
        end = now_ms()
        self.outages.append((start, end))
        return start, end

    @web.middleware
    async def _middleware(self, request: web.Request, handler):
        self.requests[request.path] += 1
        if self.is_down:
            request.transport.abort()
            raise web.HTTPServiceUnavailable()
        if any(request.path.startswith(p) for p in self.http_fail):
            return web.Response(status=500, text="mock failure")
        return await handler(request)

    # -- payload builders (shapes per official docs) ---------------------------
    def _walk(self, symbol: str) -> float:
        base, tick, _ = PRICES[symbol]
        self.price[symbol] = max(base * 0.5, self.price[symbol] + self.rng.gauss(0, base * 0.0002))
        px = round(self.price[symbol] / tick) * tick
        minute = (now_ms() // 60_000) * 60_000
        lo, hi = self.minute_range.get((symbol, minute), (px, px))
        self.minute_range[(symbol, minute)] = (min(lo, px - tick), max(hi, px + tick))   # true 1-minute range
        return px

    def _candle(self, symbol: str, minute: int, factor: float = 1.0) -> tuple[float, float]:
        lo, hi = self.minute_range.get((symbol, minute), (self.price[symbol], self.price[symbol]))
        return lo * factor * self.candle_bias, hi * factor * self.candle_bias

    def depth_payload(self, symbol: str, levels: int = 20) -> dict:
        _, tick, dec = PRICES[symbol]
        mid = self._walk(symbol)
        u0 = self.update_id
        self.update_id += self.rng.randint(20, 400)
        bids = [[f"{mid - tick * (i + 1):.{dec}f}", f"{self.rng.uniform(0.001, 25):.3f}"] for i in range(levels)]
        asks = [[f"{mid + tick * (i + 1):.{dec}f}", f"{self.rng.uniform(0.001, 25):.3f}"] for i in range(levels)]
        t = now_ms()
        return {"e": "depthUpdate", "E": t, "T": t - self.rng.randint(0, 6), "s": symbol,
                "U": u0 + 1, "u": self.update_id, "pu": u0, "b": bids, "a": asks}

    def force_order_payload(self, symbol: str) -> dict:
        _, tick, dec = PRICES[symbol]
        px = f"{self.price[symbol]:.{dec}f}"
        q = f"{self.rng.uniform(0.001, 3):.3f}"
        t = now_ms()
        return {"e": "forceOrder", "E": t, "o": {
            "s": symbol, "S": self.rng.choice(["SELL", "BUY"]), "o": "LIMIT", "f": "IOC", "q": q, "p": px,
            "ap": px, "X": "FILLED", "l": q, "z": q, "T": t - 2}}

    # -- websocket -------------------------------------------------------------
    async def h_ws(self, request: web.Request):
        streams = [s for s in request.query.get("streams", "").split("/") if s]
        is_public = request.path.startswith("/public")
        blackhole = self.blackhole_market and not is_public     # accepts the connection, then total silence:
        ws = web.WebSocketResponse(heartbeat=None, autoping=not blackhole)   # no data and no pong either
        await ws.prepare(request)
        self._ws.add(ws)
        self.ws_connections += 1

        async def pump():
            while not ws.closed:
                for st in ([] if ((self.mute_public and is_public) or blackhole) else streams):
                    symbol = st.split("@")[0].upper()
                    if symbol not in PRICES:
                        continue
                    if is_public and "@depth" in st:
                        text = json.dumps({"stream": st, "data": self.depth_payload(symbol)}, separators=(",", ":"))
                    elif not is_public and st.endswith("@forceOrder"):
                        text = json.dumps({"stream": st, "data": self.force_order_payload(symbol)},
                                          separators=(",", ":"))
                    else:
                        continue          # wrong path for this stream type: silent, like the real exchange
                    self.sent_texts.append(text)
                    del self.sent_texts[:-2000]
                    await ws.send_str(text)
                await asyncio.sleep(self.depth_interval_s if is_public else self.liq_interval_s)

        task = asyncio.ensure_future(pump())
        try:
            async for msg in ws:
                if msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._ws.discard(ws)
        return ws

    # -- Binance REST ----------------------------------------------------------
    async def h_binance_oi(self, request):
        symbol = request.query["symbol"]
        body = {"openInterest": f"{self.rng.uniform(70000, 90000):.3f}", "symbol": symbol, "time": now_ms()}
        return self._json(body)

    async def h_ls_ratio(self, request):
        symbol, period, limit = request.query["symbol"], request.query["period"], int(request.query.get("limit", 30))
        assert period == "5m"
        step = 300_000
        last = (now_ms() // step) * step
        out = []
        for i in range(limit - 1, -1, -1):
            ts = last - i * step
            r = random.Random(f"{request.path}{symbol}{ts}")
            la = r.uniform(0.4, 0.7)
            out.append({"symbol": symbol, "longShortRatio": f"{la / (1 - la):.4f}", "longAccount": f"{la:.4f}",
                        "shortAccount": f"{1 - la:.4f}", "timestamp": str(ts)})
        return self._json(out)

    async def h_time(self, request):
        return self._json({"serverTime": now_ms()})

    async def h_depth(self, request):
        symbol = request.query["symbol"]
        d = self.depth_payload(symbol, int(request.query.get("limit", 20)))
        return self._json({"lastUpdateId": d["u"], "E": d["E"], "T": d["T"], "bids": d["b"], "asks": d["a"]})

    async def h_klines(self, request):
        symbol = request.query["symbol"]
        start = int(request.query.get("startTime", now_ms()))
        o = (start // 60_000) * 60_000
        lo, hi = self._candle(symbol, o)
        return self._json([[o, f"{lo:.2f}", f"{hi:.2f}", f"{lo:.2f}", f"{hi:.2f}", "123.456",
                            o + 59_999, "12345678.9", 1000, "60.1", "6000000.1", "0"]])

    # -- OKX -------------------------------------------------------------------
    async def h_okx_oi(self, request):
        inst = request.query["instId"]
        assert request.query["instType"] == "SWAP"
        return self._json({"code": "0", "msg": "", "data": [{
            "instType": "SWAP", "instId": inst, "oi": f"{self.rng.uniform(2e6, 3e6):.0f}",
            "oiCcy": f"{self.rng.uniform(20000, 30000):.2f}", "oiUsd": f"{self.rng.uniform(2e9, 3e9):.2f}",
            "ts": str(now_ms())}]})

    def add_okx_announcement(self, title: str, publish_ms: int | None = None) -> dict:
        self._ann_seq += 1
        slug = f"okx-announcement-{self._ann_seq}"
        a = {"annType": "announcements-new-listings", "pTime": str(publish_ms or now_ms() - 3_600_000),
             "businessPTime": str(publish_ms or now_ms() - 3_600_000), "title": title, "slug": slug}
        self.okx_announcements.insert(0, a)
        return a

    async def h_okx_ann(self, request):
        details = [{"annType": a["annType"], "pTime": a["pTime"], "businessPTime": a["businessPTime"],
                    "title": a["title"], "url": f"{self.http_base}/help/{a['slug']}"}
                   for a in self.okx_announcements[:20]]
        return self._json({"code": "0", "msg": "", "data": [{"details": details, "totalPage": "1"}]})

    async def h_okx_help(self, request):
        slug = request.match_info["slug"]
        a = next((x for x in self.okx_announcements if x["slug"] == slug), None)
        if a is None:
            return web.Response(status=404, text="not found")
        html = (f"<!DOCTYPE html><html><head><title>{a['title']}</title><script>var x='ignore me';</script></head>"
                f"<body><nav>Menu Login</nav><article><h1>{a['title']}</h1><p>Dear users, body of {slug}.</p>"
                f"<p>Trading opens at 08:00 UTC &amp; more.</p></article><footer>(c) mock</footer></body></html>")
        return web.Response(text=html, content_type="text/html")

    async def h_okx_candles(self, request):
        inst = request.query["instId"]
        symbol = inst.replace("-USDT-SWAP", "USDT").replace("-", "")
        after = int(request.query.get("after", now_ms()))
        o = ((after - 1) // 60_000) * 60_000
        lo, hi = self._candle(symbol, o, 1.0001)       # another venue: tiny basis
        return self._json({"code": "0", "msg": "", "data": [[str(o), f"{lo:.2f}", f"{hi:.2f}", f"{lo:.2f}",
                                                             f"{hi:.2f}", "10", "1", "1000", "1"]]})

    # -- Binance announcements (unofficial web endpoint) -------------------------
    def add_binance_article(self, title: str, publish_ms: int | None = None) -> dict:
        self._ann_seq += 1
        a = {"id": 200000 + self._ann_seq, "code": f"code{self._ann_seq:06d}abcdef", "title": title,
             "type": 1, "releaseDate": publish_ms or now_ms() - 3_600_000}
        self.binance_articles.insert(0, a)
        return a

    async def h_bn_list(self, request):
        if self.binance_waf:
            return web.Response(status=202, text="", headers={"x-amzn-waf-action": "challenge"})
        return self._json({"code": "000000", "message": None, "messageDetail": None, "data": {"catalogs": [{
            "catalogId": 48, "parentCatalogId": None, "icon": "", "catalogName": "New Cryptocurrency Listing",
            "description": None, "catalogType": 1, "total": len(self.binance_articles),
            "articles": self.binance_articles[:20], "catalogs": []}]}, "success": True})

    async def h_bn_detail(self, request):
        if self.binance_waf:
            return web.Response(status=202, text="", headers={"x-amzn-waf-action": "challenge"})
        code = request.query["articleCode"]
        a = next((x for x in self.binance_articles if x["code"] == code), None)
        if a is None:
            return self._json({"code": "000002", "message": "not found", "data": None, "success": False})
        body = json.dumps({"node": "root", "child": [
            {"node": "element", "tag": "p", "child": [{"node": "text", "text": f"Fellow Binancians, {a['title']}."}]},
            {"node": "element", "tag": "p", "child": [{"node": "text", "text": "Details follow."}]}]})
        return self._json({"code": "000000", "message": None, "data": {
            "id": a["id"], "code": code, "title": a["title"], "body": body, "publishDate": a["releaseDate"]},
            "success": True})

    # -- DefiLlama ---------------------------------------------------------------
    async def h_stablecoins(self, request):
        assets = []
        for i, (sym, name, circ) in enumerate([("USDT", "Tether", 1.86e11), ("USDC", "USD Coin", 7.5e10),
                                               ("USDe", "Ethena USDe", 1.2e10), ("DAI", "Dai", 4.5e9),
                                               ("EURC", "EURC", 2.5e8)], start=1):
            peg = "peggedEUR" if sym == "EURC" else "peggedUSD"
            assets.append({
                "id": str(i), "name": name, "symbol": sym, "gecko_id": name.lower().replace(" ", "-"),
                "pegType": peg, "priceSource": "defillama", "pegMechanism": "fiat-backed",
                "circulating": {peg: circ}, "circulatingPrevDay": {peg: circ * 0.999},
                "circulatingPrevWeek": {peg: circ * 0.99}, "circulatingPrevMonth": {peg: circ * 0.97},
                "chainCirculating": {"Ethereum": {"current": {peg: circ * 0.5}, "circulatingPrevDay": {peg: circ * 0.5},
                                                  "circulatingPrevWeek": {peg: circ * 0.5},
                                                  "circulatingPrevMonth": {peg: circ * 0.5}},
                                     "Tron": {"current": {peg: circ * 0.5}, "circulatingPrevDay": {peg: circ * 0.5},
                                              "circulatingPrevWeek": {peg: circ * 0.5},
                                              "circulatingPrevMonth": {peg: circ * 0.5}}},
                "chains": ["Ethereum", "Tron"], "price": 1.08 if sym == "EURC" else 1.0001})
        return self._json({"peggedAssets": assets, "chains": []})

    # -- Hyperliquid ---------------------------------------------------------------
    async def h_hyperliquid(self, request):
        body = await request.json()
        if body.get("type") != "metaAndAssetCtxs":
            return web.Response(status=422, text="Failed to deserialize the JSON body into the target type")
        universe, ctxs = [], []
        for coin, px, oi in (("BTC", 100000.0, 30000.0), ("ETH", 3500.0, 600000.0), ("SOL", 180.0, 4.0e6)):
            universe.append({"name": coin, "szDecimals": 5, "maxLeverage": 40, "marginTableId": 56})
            ctxs.append({"dayNtlVlm": f"{px * oi * 0.3:.2f}", "funding": "0.0000125",
                         "impactPxs": [f"{px * 0.9999:.1f}", f"{px * 1.0001:.1f}"], "markPx": f"{px:.1f}",
                         "midPx": f"{px:.1f}", "openInterest": f"{oi:.2f}", "oraclePx": f"{px * 1.0002:.1f}",
                         "premium": "0.00031", "prevDayPx": f"{px * 0.99:.1f}"})
        return self._json([{"universe": universe, "marginTables": [], "collateralToken": 0}, ctxs])

    def _json(self, obj) -> web.Response:
        text = json.dumps(obj, separators=(",", ":"))
        self.sent_texts.append(text)
        del self.sent_texts[:-2000]
        return web.Response(text=text, content_type="application/json")


def make_config(mock: MockExchange, data_dir: str, fast: bool = True) -> dict:
    """Config that points every collector at the mock. ``fast`` shrinks all intervals."""
    f = 1.0 if not fast else None
    def iv(real, quick):
        return real if f else quick
    return {
        "data_dir": data_dir,
        "symbols": ["BTCUSDT", "ETHUSDT"],
        "notify": {"notify_on_start": False},
        "monitor": {"status_write_interval_s": iv(15, 0.2), "run_log_interval_s": iv(300, 0.5),
                    "startup_grace_s": iv(120, 0)},
        "http": {"timeout_s": 3},
        "collectors": {
            "binance_orderbook": {"ws_base": mock.ws_base + "/public", "snapshot_interval_s": iv(10, 0.2),
                                  "max_book_age_s": iv(3, 0.5), "no_data_timeout_s": iv(15, 1.0),
                                  "heartbeat_s": iv(20, 0.5), "reconnect_min_s": iv(1, 0.1),
                                  "reconnect_max_s": iv(30, 0.3)},
            "binance_liquidations": {"ws_base": mock.ws_base + "/market", "heartbeat_s": iv(20, 0.5),
                                     "alive_interval_s": iv(60, 1), "reconnect_min_s": iv(1, 0.1),
                                     "reconnect_max_s": iv(30, 0.3)},
            "binance_open_interest": {"rest_base": mock.http_base, "interval_s": iv(60, 0.3)},
            "binance_long_short_ratio": {"rest_base": mock.http_base, "interval_s": iv(300, 0.5), "offset_s": 0},
            "okx_open_interest": {"rest_base": mock.http_base, "interval_s": iv(60, 0.3)},
            "okx_announcements": {"rest_base": mock.http_base, "interval_s": iv(60, 0.3)},
            "binance_announcements": {"rest_base": mock.http_base, "interval_s": iv(60, 0.3),
                                      "article_url_prefix": mock.http_base + "/en/support/announcement/detail/"},
            "defillama_stablecoins": {"rest_base": mock.http_base, "interval_s": iv(86400, 1.0), "offset_s": 0},
            "hyperliquid_overview": {"rest_base": mock.http_base, "interval_s": iv(3600, 1.0), "offset_s": 0},
        },
    }
