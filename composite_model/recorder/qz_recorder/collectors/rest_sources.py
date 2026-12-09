"""REST polling collectors: Binance OI + long/short ratios, OKX OI, DefiLlama, Hyperliquid."""
from __future__ import annotations

import json

from .base import BadPayload, PollingCollector


def _json(text: str):
    try:
        return json.loads(text)
    except ValueError as e:
        raise BadPayload(f"response is not JSON: {text[:120]!r}") from e


class BinanceOpenInterestCollector(PollingCollector):
    """``GET /fapi/v1/openInterest?symbol=`` (weight 1) once a minute per symbol."""

    data_type = "binance_open_interest"

    def make_keys(self):
        return self.ctx.config.symbols

    async def poll_key(self, key: str) -> None:
        url = f"{self.cfg['rest_base'].rstrip('/')}/fapi/v1/openInterest"
        r = await self.http("GET", url, params={"symbol": key})
        d = _json(r.text)
        if not isinstance(d, dict) or "openInterest" not in d:
            raise BadPayload(f"unexpected payload: {r.text[:160]!r}")
        self.record(key, r.recv_ms, r.body, {"symbol": key, "endpoint": "/fapi/v1/openInterest",
                                             "request_time_ms": r.request_ms})


LS_RATIO_ENDPOINTS = {
    "top_account": "/futures/data/topLongShortAccountRatio",
    "top_position": "/futures/data/topLongShortPositionRatio",
    "global_account": "/futures/data/globalLongShortAccountRatio",
}


class BinanceLongShortRatioCollector(PollingCollector):
    """Top-trader (accounts, positions) and global long/short ratios, period 5m.

    Each poll asks for the latest ``limit`` bars (default 12 = 1 hour) so a short
    outage heals itself; the clean step keeps the FIRST time we saw each bar.
    Binance only keeps ~30 days of history for these endpoints.
    """

    data_type = "binance_long_short_ratio"

    def make_keys(self):
        return [f"{rt}.{s}" for s in self.ctx.config.symbols for rt in LS_RATIO_ENDPOINTS]

    async def poll_key(self, key: str) -> None:
        ratio_type, symbol = key.split(".", 1)
        path = LS_RATIO_ENDPOINTS[ratio_type]
        url = f"{self.cfg['rest_base'].rstrip('/')}{path}"
        params = {"symbol": symbol, "period": self.cfg.get("period", "5m"), "limit": str(self.cfg.get("limit", 12))}
        r = await self.http("GET", url, params=params)
        d = _json(r.text)
        if not isinstance(d, list) or (d and "longShortRatio" not in d[0]):
            raise BadPayload(f"unexpected payload: {r.text[:160]!r}")
        if not d:
            raise BadPayload("empty list")
        self.record(key, r.recv_ms, r.body, {"symbol": symbol, "ratio_type": ratio_type, "endpoint": path,
                                             "period": params["period"], "request_time_ms": r.request_ms})


class OkxOpenInterestCollector(PollingCollector):
    """``GET /api/v5/public/open-interest?instType=SWAP&instId=`` once a minute (cross-check source)."""

    data_type = "okx_open_interest"

    def make_keys(self):
        ids = self.cfg.get("inst_ids") or {}
        return [s for s in self.ctx.config.symbols if s in ids]

    async def poll_key(self, key: str) -> None:
        inst_id = self.cfg["inst_ids"][key]
        url = f"{self.cfg['rest_base'].rstrip('/')}/api/v5/public/open-interest"
        r = await self.http("GET", url, params={"instType": "SWAP", "instId": inst_id})
        d = _json(r.text)
        if not isinstance(d, dict) or str(d.get("code")) != "0" or not d.get("data"):
            raise BadPayload(f"OKX error or empty data: {r.text[:160]!r}")
        self.record(key, r.recv_ms, r.body, {"symbol": key, "inst_id": inst_id,
                                             "endpoint": "/api/v5/public/open-interest",
                                             "request_time_ms": r.request_ms})


class DefiLlamaStablecoinCollector(PollingCollector):
    """``GET https://stablecoins.llama.fi/stablecoins?includePrices=true`` once a day."""

    data_type = "stablecoin_supply"

    async def poll_key(self, key: str) -> None:
        url = f"{self.cfg['rest_base'].rstrip('/')}/stablecoins"
        r = await self.http("GET", url, params={"includePrices": "true"})
        d = _json(r.text)
        if not isinstance(d, dict) or not isinstance(d.get("peggedAssets"), list) or not d["peggedAssets"]:
            raise BadPayload(f"unexpected payload: {r.text[:160]!r}")
        self.record(key, r.recv_ms, r.body, {"endpoint": "/stablecoins?includePrices=true",
                                             "request_time_ms": r.request_ms})


class HyperliquidOverviewCollector(PollingCollector):
    """``POST https://api.hyperliquid.xyz/info`` ``{"type": "metaAndAssetCtxs"}`` once an hour."""

    data_type = "hyperliquid_overview"

    async def poll_key(self, key: str) -> None:
        url = f"{self.cfg['rest_base'].rstrip('/')}/info"
        r = await self.http("POST", url, json_body={"type": "metaAndAssetCtxs"},
                            headers={"Content-Type": "application/json"})
        d = _json(r.text)
        if not (isinstance(d, list) and len(d) == 2 and isinstance(d[0], dict) and "universe" in d[0]
                and isinstance(d[1], list)):
            raise BadPayload(f"unexpected payload: {r.text[:160]!r}")
        self.record(key, r.recv_ms, r.body, {"endpoint": "/info", "request": {"type": "metaAndAssetCtxs"},
                                             "request_time_ms": r.request_ms})
