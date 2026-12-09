"""Collector registry: config name -> class."""
from __future__ import annotations

from .announcements import BinanceAnnouncementCollector, OkxAnnouncementCollector
from .binance_ws import BinanceLiquidationCollector, BinanceOrderBookCollector
from .bstage import (BinanceAnnouncementOfficialWsCollector, FredMacroCollector, GrokXCollector,
                     NewsAggregatorCollector)
from .rest_sources import (BinanceLongShortRatioCollector, BinanceOpenInterestCollector,
                           DefiLlamaStablecoinCollector, HyperliquidOverviewCollector,
                           OkxOpenInterestCollector)

A_STAGE = {
    "binance_orderbook": BinanceOrderBookCollector,
    "binance_liquidations": BinanceLiquidationCollector,
    "binance_open_interest": BinanceOpenInterestCollector,
    "binance_long_short_ratio": BinanceLongShortRatioCollector,
    "okx_open_interest": OkxOpenInterestCollector,
    "okx_announcements": OkxAnnouncementCollector,
    "binance_announcements": BinanceAnnouncementCollector,
    "defillama_stablecoins": DefiLlamaStablecoinCollector,
    "hyperliquid_overview": HyperliquidOverviewCollector,
}

B_STAGE = {
    "news_aggregator": NewsAggregatorCollector,
    "fred_macro": FredMacroCollector,
    "x_grok": GrokXCollector,
    "binance_announcements_official_ws": BinanceAnnouncementOfficialWsCollector,
}

REGISTRY = {**A_STAGE, **B_STAGE}
