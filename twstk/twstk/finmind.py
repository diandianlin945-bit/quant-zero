"""FinMind v4 client with a persistent hourly budget and stop conditions.

* At most config.FINMIND_MAX_PER_HOUR requests in any rolling 60 minutes,
  shared across processes through a locked state file.
* Every 100 calls the account's own counter (user_info) is checked too.
* HTTP 402 / "upper limit" / any warning text -> halt() (stop condition 2).
* A dataset that needs a paid tier raises NeedsPaidTier so the caller can use
  a free path (per-stock queries); if none exists the caller halts
  (stop condition 1). Nothing here ever pays or upgrades.
"""
from __future__ import annotations

import fcntl
import json
import logging
import time
from typing import Optional

import pandas as pd
import requests

from . import config, guard

log = logging.getLogger("twstk")

API = "https://api.finmindtrade.com/api/v4/data"
USER_INFO = "https://api.web.finmindtrade.com/v2/user_info"


class NeedsPaidTier(RuntimeError):
    pass


class RateLimiter:
    def __init__(self, max_per_hour: int, path=None, clock=time.time, sleep=time.sleep):
        self.max = max_per_hour
        self.path = path or (config.STATE / "finmind_calls.json")
        self.clock = clock
        self.sleep = sleep

    def _load(self, f) -> list:
        f.seek(0)
        raw = f.read()
        try:
            return json.loads(raw) if raw else []
        except json.JSONDecodeError:
            return []

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            guard.wait_out_quiet_window(log)
            with open(self.path, "a+", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                now = self.clock()
                calls = [t for t in self._load(f) if now - t < 3600]
                if len(calls) < self.max:
                    calls.append(now)
                    f.seek(0)
                    f.truncate()
                    f.write(json.dumps(calls))
                    return
                wait = 3600 - (now - min(calls)) + 1
            log.info("FinMind hourly budget used (%d); sleeping %.0fs", self.max, wait)
            self.sleep(min(wait, 600))


class FinMind:
    def __init__(self, token: Optional[str], limiter: Optional[RateLimiter] = None,
                 session: Optional[requests.Session] = None):
        if not token:
            guard.halt("找不到 FinMind token（~/.finmind.env），不在聊天中索取金鑰")
        self.token = token
        self.limiter = limiter or RateLimiter(config.FINMIND_MAX_PER_HOUR)
        self.s = session or requests.Session()
        self.calls = 0

    # -- account usage ---------------------------------------------------
    def user_info(self) -> dict:
        r = self.s.get(USER_INFO, params={"token": self.token}, timeout=30)
        if r.status_code != 200:
            return {}
        j = r.json()
        self._scan_for_warning(j)
        return j

    def _check_usage(self) -> None:
        info = self.user_info()
        used, limit = info.get("user_count"), info.get("api_request_limit")
        if used is None or not limit:
            return
        if used >= limit * config.FINMIND_STOP_AT_USAGE:
            log.info("FinMind account counter %s/%s; waiting 10 min", used, limit)
            time.sleep(600)

    @staticmethod
    def _scan_for_warning(j: dict) -> None:
        msg = str(j.get("msg", "")) + " " + str(j.get("message", ""))
        low = msg.lower()
        if "upper limit" in low or "warning" in low or "警告" in msg or "ban" in low or "suspend" in low:
            guard.halt(f"FinMind 用量/帳號警告：{msg.strip()[:200]}")

    # -- data ------------------------------------------------------------
    def get(self, dataset: str, data_id: Optional[str] = None, start_date: Optional[str] = None,
            end_date: Optional[str] = None) -> pd.DataFrame:
        params = {"dataset": dataset}
        if data_id:
            params["data_id"] = data_id
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        headers = {"Authorization": f"Bearer {self.token}"}
        backoff = 5
        for attempt in range(6):
            self.limiter.acquire()
            self.calls += 1
            if self.calls % 100 == 0:
                self._check_usage()
            try:
                r = self.s.get(API, params=params, headers=headers, timeout=90)
            except requests.RequestException as e:
                log.warning("FinMind network error %s (attempt %d)", type(e).__name__, attempt + 1)
                time.sleep(backoff)
                backoff *= 2
                continue
            if r.status_code == 402:
                guard.halt("FinMind 回 402：用量達上限")
            if r.status_code in (401, 403):
                guard.halt(f"FinMind 回 {r.status_code}：token 或帳號權限問題")
            if r.status_code >= 500:
                time.sleep(backoff)
                backoff *= 2
                continue
            try:
                j = r.json()
            except ValueError:
                time.sleep(backoff)
                backoff *= 2
                continue
            self._scan_for_warning(j)
            msg = str(j.get("msg", ""))
            if j.get("status") == 200 or msg == "success":
                return pd.DataFrame(j.get("data", []))
            low = msg.lower()
            if "level" in low or "sponsor" in low or "backer" in low or "update your user" in low:
                raise NeedsPaidTier(f"{dataset}: {msg[:160]}")
            log.warning("FinMind %s unexpected reply status=%s msg=%s", dataset, j.get("status"), msg[:200])
            time.sleep(backoff)
            backoff *= 2
        raise RuntimeError(f"FinMind {dataset} {data_id} failed after retries")
