"""Pluggable notifier.

Every notification is ALWAYS appended to ``logs/notifications.jsonl``.
Optional extra channels are switched on purely by environment variables
(the owner has not chosen a channel yet):

* Telegram:  ``TELEGRAM_BOT_TOKEN`` + ``TELEGRAM_CHAT_ID``
* Generic webhook (Slack / Discord / anything that accepts a JSON POST):
  ``NOTIFY_WEBHOOK_URL`` - the body is ``{"text": "...", "content": "..."}``

Only the Python standard library is used here, so the hourly self-check stays tiny.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from .storage import append_jsonl
from .timeutil import iso_utc, now_ms

log = logging.getLogger("qz_recorder.notifier")


class Notifier:
    def __init__(self, log_path: Path, env: dict[str, str] | None = None, timeout_s: float = 10.0,
                 sender: Callable[[str, bytes, dict], None] | None = None):
        self.log_path = Path(log_path)
        self.env = dict(os.environ if env is None else env)
        self.timeout_s = timeout_s
        self._sender = sender or self._http_post

    # -- channels ----------------------------------------------------------
    def channels(self) -> list[str]:
        ch = ["local_log"]
        if self.env.get("TELEGRAM_BOT_TOKEN") and self.env.get("TELEGRAM_CHAT_ID"):
            ch.append("telegram")
        if self.env.get("NOTIFY_WEBHOOK_URL"):
            ch.append("webhook")
        return ch

    def _http_post(self, url: str, body: bytes, headers: dict) -> None:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (https only, owner-configured)
            resp.read()

    # -- API ---------------------------------------------------------------
    def send(self, level: str, title: str, text: str = "") -> dict:
        """Send a notification. Never raises: a broken channel must not stop recording."""
        ts = now_ms()
        delivered: dict[str, str] = {"local_log": "ok"}
        message = f"[{level.upper()}] {title}\n{text}".strip()
        if "telegram" in self.channels():
            try:
                url = f"https://api.telegram.org/bot{self.env['TELEGRAM_BOT_TOKEN']}/sendMessage"
                body = urllib.parse.urlencode({
                    "chat_id": self.env["TELEGRAM_CHAT_ID"], "text": message[:3900],
                    "disable_web_page_preview": "true",
                }).encode()
                self._sender(url, body, {"Content-Type": "application/x-www-form-urlencoded"})
                delivered["telegram"] = "ok"
            except Exception as e:  # noqa: BLE001
                delivered["telegram"] = f"failed: {type(e).__name__}"
        if "webhook" in self.channels():
            try:
                body = json.dumps({"text": message, "content": message[:1900]}).encode()
                self._sender(self.env["NOTIFY_WEBHOOK_URL"], body, {"Content-Type": "application/json"})
                delivered["webhook"] = "ok"
            except Exception as e:  # noqa: BLE001
                delivered["webhook"] = f"failed: {type(e).__name__}"
        rec = {"time_ms": ts, "time_utc": iso_utc(ts), "level": level, "title": title,
               "text": text, "delivered": delivered}
        try:
            append_jsonl(self.log_path, rec)
        except OSError as e:
            log.error("cannot write notification log: %s", e)
        log.info("notification [%s] %s (%s)", level, title, delivered)
        return rec
