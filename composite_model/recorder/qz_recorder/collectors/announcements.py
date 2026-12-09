"""Exchange announcement collectors (OKX: official API, Binance: unofficial web endpoint).

How one poll works (every minute):

1. fetch the announcement LIST;
2. if the list is byte-identical to the previous poll, write a tiny ``heartbeat``
   line (proof that we polled), otherwise write the full response as a ``list`` line;
3. for every announcement id never seen before, remember OUR receive time of that
   list response (``first_seen_recv_time_ms`` - this is the available time, NOT the
   publish time claimed by the exchange) and fetch the announcement body;
4. write one ``detail`` line per new announcement (body verbatim as received).

Items found on the very first poll (empty memory) are flagged ``baseline``: they
were published before we started, so their receive time says nothing about when
they became available.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from urllib.parse import urlsplit

from ..storage import read_json, write_json_atomic
from ..timeutil import now_ms
from .base import BadPayload, PollingCollector

MAX_SEEN = 5000
MAX_DETAIL_ATTEMPTS = 3


class AnnouncementCollector(PollingCollector):
    data_type = "announcements"
    source = ""

    def __init__(self, name, cfg, ctx):
        super().__init__(name, cfg, ctx)
        self._state_path = ctx.paths.state / f"announcements_{self.source}.json"
        st = read_json(self._state_path, {}) or {}
        self._seen: dict[str, int] = dict(st.get("seen") or {})
        self._pending: list[dict] = list(st.get("pending") or [])
        self._last_sha: str | None = st.get("last_list_sha")
        self._last_poll_ms: int | None = st.get("last_poll_ms")
        self.new_items = 0

    def make_keys(self):
        return [self.source]

    # -- source specific ----------------------------------------------------
    def list_request(self) -> tuple[str, dict, dict]:  # pragma: no cover - abstract
        raise NotImplementedError

    def parse_list(self, text: str) -> list[dict]:  # pragma: no cover - abstract
        """-> [{"id", "title", "url", "claimed_publish_time_ms", ...}] or raise BadPayload."""
        raise NotImplementedError

    def detail_request(self, item: dict) -> tuple[str, dict, dict]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _detail_host_ok(self, url: str) -> bool:
        """Only follow links that stay on the exchange's own site (same scheme, same domain)."""
        parts = urlsplit(url)
        base = urlsplit(self.cfg["rest_base"])
        base_host = (base.hostname or "").removeprefix("www.")
        allowed = self.cfg.get("detail_host_suffixes") or [base_host]
        host = parts.hostname or ""
        return parts.scheme == base.scheme and any(host == a or host.endswith("." + a.lstrip(".")) for a in allowed)

    # -- poll ---------------------------------------------------------------
    def _save_state(self) -> None:
        if len(self._seen) > MAX_SEEN:
            keep = sorted(self._seen.items(), key=lambda kv: kv[1])[-MAX_SEEN:]
            self._seen = dict(keep)
        write_json_atomic(self._state_path, {
            "seen": self._seen, "pending": self._pending,
            "last_list_sha": self._last_sha, "last_poll_ms": self._last_poll_ms,
        })

    async def poll_key(self, key: str) -> None:
        url, params, headers = self.list_request()
        r = await self.http("GET", url, params=params, headers=headers)
        items = self.parse_list(r.text)
        sha = hashlib.sha256(r.body).hexdigest()
        common = {"source": self.source, "request_time_ms": r.request_ms}
        if sha != self._last_sha:
            self.record(key, r.recv_ms, r.body, {**common, "sha256": sha, "n_items": len(items)},
                        kind="list", count=False)
        else:
            self.record(key, r.recv_ms, "", {**common, "unchanged_sha256": sha}, kind="heartbeat", count=False)
        baseline = not self._seen
        for it in items:
            if it["id"] in self._seen:
                continue
            self._seen[it["id"]] = r.recv_ms
            self._pending.append({**it, "first_seen_recv_time_ms": r.recv_ms,
                                  "prev_poll_recv_time_ms": self._last_poll_ms,
                                  "baseline": baseline, "attempts": 0})
            self.new_items += 1
        self._last_sha, self._last_poll_ms = sha, r.recv_ms
        try:
            await self._process_pending(key)
        finally:
            self._save_state()

    async def _process_pending(self, key: str) -> None:
        budget = int(self.cfg.get("max_details_per_poll", 5))
        todo, self._pending = self._pending[:budget], self._pending[budget:]
        retry: list[dict] = []
        for i, item in enumerate(todo):
            meta = {"source": self.source, **{k: v for k, v in item.items() if k != "attempts"}}
            if not self.cfg.get("fetch_body", True):
                self.record(key, now_ms(), "", {**meta, "detail_status": "not_fetched"}, kind="detail")
                continue
            try:
                d_url, d_params, d_headers = self.detail_request(item)
                if not self._detail_host_ok(d_url):
                    raise BadPayload(f"detail URL host not allowed: {d_url[:120]}")
                if i:
                    await asyncio.sleep(0.4)
                d = await self.http("GET", d_url, params=d_params, headers=d_headers,
                                    max_bytes=int(self.cfg.get("max_body_bytes", 2_000_000)))
                self.record(key, d.recv_ms, d.body, {
                    **meta, "detail_status": "ok", "detail_url": d_url,
                    "detail_content_type": d.headers.get("content-type", ""),
                    "detail_request_time_ms": d.request_ms}, kind="detail")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the title is still recorded
                item["attempts"] = item.get("attempts", 0) + 1
                if item["attempts"] >= MAX_DETAIL_ATTEMPTS:
                    self.record(key, now_ms(), "", {**meta, "detail_status": "failed",
                                                    "detail_error": f"{type(e).__name__}: {e}"[:300]}, kind="detail")
                else:
                    retry.append(item)
        self._pending = retry + self._pending

    def status(self):
        st = super().status()
        st.update(new_items_this_run=self.new_items, pending_details=len(self._pending))
        return st


class OkxAnnouncementCollector(AnnouncementCollector):
    """Official: ``GET /api/v5/support/announcements`` (public, 5 requests / 2 s).

    The API returns title + link + publish time only - NO body. The body is taken
    from the linked help-centre web page (best effort, HTML stored verbatim).
    """

    source = "okx"

    def list_request(self):
        url = f"{self.cfg['rest_base'].rstrip('/')}/api/v5/support/announcements"
        return url, {"page": "1"}, {"Accept-Language": self.cfg.get("accept_language", "en-US")}

    def parse_list(self, text: str) -> list[dict]:
        try:
            d = json.loads(text)
            if str(d.get("code")) != "0":
                raise BadPayload(f"OKX error: {text[:160]!r}")
            details = d["data"][0]["details"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise BadPayload(f"unexpected payload: {text[:160]!r}") from e
        out = []
        for a in details:
            url = a.get("url")
            if not url:
                continue
            out.append({"id": url, "title": a.get("title"), "url": url, "ann_type": a.get("annType"),
                        "claimed_publish_time_ms": _to_int(a.get("pTime")),
                        "claimed_business_time_ms": _to_int(a.get("businessPTime"))})
        return out

    def detail_request(self, item):
        return item["url"], {}, {"Accept": "text/html,*/*",
                                 "Accept-Language": self.cfg.get("accept_language", "en-US")}


class BinanceAnnouncementCollector(AnnouncementCollector):
    """UNOFFICIAL: Binance has no documented key-less REST API for announcements.

    This polls the JSON endpoint used by Binance's own announcement web page. It is
    undocumented, may change without notice and is protected by a web firewall that
    can answer with a challenge (HTTP 202/403) instead of data. The recorder never
    tries to get around that: such answers are simply logged as a gap. See
    ``查證報告.md`` for the alternatives (official signed WebSocket feed, B stage).
    """

    source = "binance"

    def list_request(self):
        url = f"{self.cfg['rest_base'].rstrip('/')}{self.cfg['list_path']}"
        return url, dict(self.cfg.get("list_params") or {}), {"lang": "en", "clienttype": "web"}

    def parse_list(self, text: str) -> list[dict]:
        try:
            d = json.loads(text)
            catalogs = d["data"]["catalogs"]
        except (ValueError, KeyError, TypeError) as e:
            raise BadPayload(f"unexpected payload: {text[:160]!r}") from e
        out = []
        for c in catalogs or []:
            for a in c.get("articles") or []:
                code = a.get("code")
                if not code:
                    continue
                out.append({"id": str(a.get("id") or code), "code": code, "title": a.get("title"),
                            "url": f"{self.cfg['article_url_prefix']}{code}",
                            "catalog_id": c.get("catalogId"), "catalog_name": c.get("catalogName"),
                            "claimed_publish_time_ms": _to_int(a.get("releaseDate"))})
        return out

    def detail_request(self, item):
        url = f"{self.cfg['rest_base'].rstrip('/')}{self.cfg['detail_path']}"
        return url, {"articleCode": item["code"]}, {"lang": "en", "clienttype": "web"}


def _to_int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
