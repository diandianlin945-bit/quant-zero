"""B stage - plug-in points only. NOTHING here makes a real call yet.

These sources need keys that only the owner can create. Each class documents
exactly what has to be implemented; until then the recorder skips them and the
A stage runs normally. Keys are read from environment variables (never from the
YAML file, never committed): see ``deploy/recorder.env.example``.

To implement one: subclass behaviour goes into ``poll_key`` (REST) exactly like
the collectors in ``rest_sources.py``; add a transform in ``clean.py`` and a
description file under ``資料說明/``.
"""
from __future__ import annotations

import os

from .base import PollingCollector


class _BStageStub(PollingCollector):
    stage = "B"
    todo = ""

    @classmethod
    def ready(cls, cfg: dict, env: dict | None = None) -> tuple[bool, str]:
        env = os.environ if env is None else env
        if not env.get(cfg.get("api_key_env", "")):
            return False, f"key missing (environment variable {cfg.get('api_key_env')})"
        return False, f"not implemented yet - {cls.todo}"

    async def poll_key(self, key: str) -> None:
        raise NotImplementedError(self.todo)


class NewsAggregatorCollector(_BStageStub):
    """TODO(B stage): news aggregator API (free key).

    * poll every ``interval_s``; store each response verbatim;
    * available_time_ms MUST be our receive time of the first response that
      contained the item (never the article's publish time);
    * the provider is the owner's choice (decision list in README).
    """

    data_type = "news"
    todo = "choose a news aggregator, then implement NewsAggregatorCollector.poll_key"


class FredMacroCollector(_BStageStub):
    """TODO(B stage): FRED macro data + release calendar (free key).

    * FIRST-RELEASE values, not revised ones: query ALFRED vintages
      (``/fred/series/observations`` with ``realtime_start`` / ``realtime_end`` or
      ``output_type=4`` "initial release only") and keep ``realtime_start``;
    * official release times: ``/fred/releases/dates`` and ``/fred/release/dates``
      (FRED gives dates; exact clock times come from the publishing agency's
      calendar and must be stored as a separate table);
    * event_time = observation period, available_time = official first release time.
    """

    data_type = "fred_macro"
    todo = "implement FredMacroCollector.poll_key using ALFRED first-release vintages"


class GrokXCollector(_BStageStub):
    """TODO(B stage): fixed list of X accounts through the Grok API (pay per use).

    * ``accounts``: fixed list from the config; ``monthly_budget_usd``: hard cap set
      by the owner. Keep a spend ledger in ``state/`` and STOP calling when the cap
      is reached (and notify);
    * available_time_ms = our receive time; store the post's own timestamp separately.
    """

    data_type = "x_posts"
    todo = "implement GrokXCollector.poll_key with a monthly spend cap"

    @classmethod
    def ready(cls, cfg, env=None):
        ok, why = super().ready(cfg, env)
        if not cfg.get("monthly_budget_usd"):
            return False, "monthly_budget_usd is 0 - the owner has not set a spending cap"
        return ok, why


class BinanceAnnouncementOfficialWsCollector(_BStageStub):
    """TODO(B stage): Binance's OFFICIAL announcement feed (needs an API key).

    Binance documents a signed WebSocket topic ``com_announcement_en`` (developer
    docs section "CMS"). It needs an API key + secret to sign the connection URL -
    a key with every permission switched off is enough, but it still requires a
    Binance account, so it cannot be part of the key-less A stage. When built it
    should replace the unofficial web endpoint used by ``BinanceAnnouncementCollector``.
    Connection details must be taken from the official docs at implementation time.
    """

    data_type = "announcements"
    todo = "implement the signed com_announcement_en WebSocket topic"

    @classmethod
    def ready(cls, cfg, env=None):
        env = os.environ if env is None else env
        if not (env.get(cfg.get("api_key_env", "")) and env.get(cfg.get("api_secret_env", ""))):
            return False, "read-only Binance API key/secret missing"
        return False, f"not implemented yet - {cls.todo}"
