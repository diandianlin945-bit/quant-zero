"""Telegram notifications via the existing bot (credentials from tg.env)."""
from __future__ import annotations

import logging

import requests

from . import creds

log = logging.getLogger("twstk")
PREFIX = "[twstk] "


def send(text: str) -> bool:
    token, chat = creds.telegram()
    if not (token and chat):
        log.warning("telegram not configured; message not sent:\n%s", text)
        return False
    ok = True
    body = PREFIX + text
    for i in range(0, len(body), 3800):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": body[i:i + 3800], "disable_web_page_preview": True},
                timeout=20,
            )
            if r.status_code != 200:
                ok = False
                log.warning("telegram status %s", r.status_code)
        except requests.RequestException as e:  # never let notification break a job
            ok = False
            log.warning("telegram error: %s", type(e).__name__)
    return ok
