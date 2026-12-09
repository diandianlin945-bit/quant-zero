"""Configuration: one YAML file, deep-merged over the defaults below.

The shipped ``config.yaml`` documents every option; this module only makes sure
that a missing key never crashes the recorder.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "data_dir": "/var/lib/composite-recorder",
    "symbols": ["BTCUSDT", "ETHUSDT"],
    "storage": {
        "fsync_interval_s": 10,
        "zstd_level": 10,
        "parquet_zstd_level": 9,
    },
    "http": {
        "timeout_s": 15,
        "user_agent": "composite-recorder/0.1",
    },
    "monitor": {
        "stale_multiplier": 5,          # spec: alert when silent for > 5x the frequency
        "status_write_interval_s": 15,
        "run_log_interval_s": 300,
        "disk_warn_percent": 70,        # spec: notify above 70 %
        "disk_critical_percent": 90,
        "startup_grace_s": 120,
    },
    "notify": {
        "notify_on_start": True,
        "http_timeout_s": 10,
    },
    "collectors": {
        "binance_orderbook": {
            "enabled": True,
            "ws_base": "wss://fstream.binance.com/public",
            "stream_suffix": "@depth20@500ms",
            "snapshot_interval_s": 10,
            "max_book_age_s": 3,
            "no_data_timeout_s": 15,
            "heartbeat_s": 20,
            "max_connection_age_s": 82800,   # Binance closes every connection after 24 h
        },
        "binance_liquidations": {
            "enabled": True,
            "ws_base": "wss://fstream.binance.com/market",
            "stream_suffix": "@forceOrder",
            "heartbeat_s": 20,
            "alive_interval_s": 60,          # "frequency" used by the staleness check
            "max_quiet_s": 86400,            # no liquidation at all for this long => suspicious
            "max_connection_age_s": 82800,
        },
        "binance_open_interest": {
            "enabled": True,
            "rest_base": "https://fapi.binance.com",
            "interval_s": 60,
        },
        "binance_long_short_ratio": {
            "enabled": True,
            "rest_base": "https://fapi.binance.com",
            "interval_s": 300,
            "offset_s": 30,
            "period": "5m",
            "limit": 12,
        },
        "okx_open_interest": {
            "enabled": True,
            "rest_base": "https://www.okx.com",
            "interval_s": 60,
            "inst_ids": {"BTCUSDT": "BTC-USDT-SWAP", "ETHUSDT": "ETH-USDT-SWAP"},
        },
        "okx_announcements": {
            "enabled": True,
            "rest_base": "https://www.okx.com",
            "interval_s": 60,
            "accept_language": "en-US",
            "fetch_body": True,
            "max_details_per_poll": 5,
            "max_body_bytes": 2_000_000,
        },
        "binance_announcements": {
            "enabled": True,
            "rest_base": "https://www.binance.com",
            "list_path": "/bapi/apex/v1/public/apex/cms/article/list/query",
            "list_params": {"type": "1", "pageNo": "1", "pageSize": "20"},
            "detail_path": "/bapi/apex/v1/public/apex/cms/article/detail/query",
            "article_url_prefix": "https://www.binance.com/en/support/announcement/detail/",
            "interval_s": 60,
            "fetch_body": True,
            "max_details_per_poll": 5,
            "max_body_bytes": 2_000_000,
        },
        "defillama_stablecoins": {
            "enabled": True,
            "rest_base": "https://stablecoins.llama.fi",
            "interval_s": 86400,
            "offset_s": 600,
        },
        "hyperliquid_overview": {
            "enabled": True,
            "rest_base": "https://api.hyperliquid.xyz",
            "interval_s": 3600,
            "offset_s": 5,
        },
        # ---- B stage: plug-in points only, need the owner's keys (see bstage.py) ----
        "news_aggregator": {"enabled": False, "api_key_env": "NEWS_API_KEY", "interval_s": 60},
        "fred_macro": {"enabled": False, "api_key_env": "FRED_API_KEY", "interval_s": 3600},
        "x_grok": {
            "enabled": False,
            "api_key_env": "XAI_API_KEY",
            "interval_s": 900,
            "monthly_budget_usd": 0,
            "accounts": [],
        },
        "binance_announcements_official_ws": {
            "enabled": False,
            "api_key_env": "BINANCE_READONLY_API_KEY",
            "api_secret_env": "BINANCE_READONLY_API_SECRET",
        },
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """Thin wrapper around the merged configuration dictionary."""

    def __init__(self, data: dict[str, Any], source: str = "<defaults>"):
        self.data = _deep_merge(DEFAULTS, data or {})
        self.source = source
        self.data["symbols"] = [str(s).upper() for s in self.data["symbols"]]

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls({})
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{p}: top level of the config must be a mapping")
        return cls(data, source=str(p))

    # convenient accessors -------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return Path(self.data["data_dir"])

    @property
    def symbols(self) -> list[str]:
        return list(self.data["symbols"])

    def collector(self, name: str) -> dict[str, Any]:
        return self.data["collectors"].get(name, {})

    def section(self, name: str) -> dict[str, Any]:
        return self.data.get(name, {})

    def fingerprint(self) -> str:
        blob = json.dumps(self.data, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


class Paths:
    """All locations inside the dedicated data directory."""

    def __init__(self, data_dir: Path):
        self.root = Path(data_dir)
        self.raw = self.root / "raw"
        self.clean = self.root / "clean"
        self.logs = self.root / "logs"
        self.state = self.root / "state"
        self.gaps = self.logs / "gaps.jsonl"
        self.runs = self.logs / "runs.jsonl"
        self.notifications = self.logs / "notifications.jsonl"
        self.archive_log = self.logs / "archive_log.jsonl"
        self.daily_summary = self.logs / "daily_summary"
        self.status = self.state / "status.json"
        self.alerts = self.state / "alerts.json"

    def ensure(self) -> None:
        for d in (self.raw, self.clean, self.logs, self.state, self.daily_summary):
            d.mkdir(parents=True, exist_ok=True)
