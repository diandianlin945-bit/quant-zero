"""The always-on recorder process: starts every enabled collector and keeps them running."""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import uuid
from typing import Any

import aiohttp

from . import __version__
from .collectors import A_STAGE, B_STAGE
from .collectors.base import Collector, Context
from .config import Config, Paths
from .notifier import Notifier
from .storage import GapLog, RawWriter, append_jsonl, load_gaps, read_json, write_json_atomic
from .timeutil import iso_utc, now_ms

log = logging.getLogger("qz_recorder.app")


class RecorderApp:
    def __init__(self, config: Config, env: dict[str, str] | None = None):
        self.config = config
        self.env = dict(os.environ if env is None else env)
        self.paths = Paths(config.data_dir)
        self.collectors: list[Collector] = []
        self.skipped: dict[str, str] = {}
        self.stop = asyncio.Event()
        self.run_id = uuid.uuid4().hex[:12]
        self.started_ms = 0
        self.ctx: Context | None = None
        self._restarts: dict[str, int] = {}

    # -- lifecycle -----------------------------------------------------------
    def _build(self, session: aiohttp.ClientSession) -> None:
        mon = self.config.section("notify")
        notifier = Notifier(self.paths.notifications, self.env, float(mon.get("http_timeout_s", 10)))
        prev_status = read_json(self.paths.status, {}) or {}
        open_gaps: dict[tuple[str, str], dict[str, Any]] = {}
        for g in load_gaps(self.paths.gaps):
            if g.get("end_ms") is None and "start_ms" in g:
                open_gaps.setdefault((g.get("data_type"), g.get("key")), g)
        self.ctx = Context(
            config=self.config, paths=self.paths,
            raw=RawWriter(self.paths.raw, float(self.config.section("storage").get("fsync_interval_s", 10))),
            gaps=GapLog(self.paths.gaps), notifier=notifier, session=session, run_id=self.run_id,
            stop=self.stop, started_ms=self.started_ms, prev_status=prev_status, open_gaps=open_gaps,
        )
        for name, cls in A_STAGE.items():
            cfg = self.config.collector(name)
            if not cfg.get("enabled", False):
                self.skipped[name] = "disabled in config"
                continue
            self.collectors.append(cls(name, cfg, self.ctx))
        for name, cls in B_STAGE.items():
            cfg = self.config.collector(name)
            if not cfg.get("enabled", False):
                self.skipped[name] = "B stage - disabled (waiting for the owner's key)"
                continue
            ok, why = cls.ready(cfg, self.env)
            if not ok:
                self.skipped[name] = f"B stage - skipped: {why}"
                log.warning("%s enabled in config but skipped: %s", name, why)
                continue
            self.collectors.append(cls(name, cfg, self.ctx))

    async def _supervise(self, c: Collector) -> None:
        """A bug in one collector must not take the others down: log, wait, restart it."""
        while not self.stop.is_set():
            try:
                await c.run()
                return
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                n = self._restarts[c.name] = self._restarts.get(c.name, 0) + 1
                log.exception("collector %s crashed (restart #%d)", c.name, n)
                if n in (1, 10, 100):
                    await asyncio.to_thread(self.ctx.notifier.send, "warning", f"錄製元件 {c.name} 發生錯誤，已自動重啟",
                                            f"第 {n} 次。詳見 logs/recorder.log")
                try:
                    await asyncio.wait_for(self.stop.wait(), timeout=min(60.0, 5.0 * n))
                except asyncio.TimeoutError:
                    pass

    def status(self) -> dict[str, Any]:
        return {
            "version": __version__, "pid": os.getpid(), "run_id": self.run_id,
            "started_ms": self.started_ms, "updated_ms": now_ms(),
            "config_fingerprint": self.config.fingerprint(),
            "collectors": {c.name: c.status() for c in self.collectors},
            "skipped": self.skipped,
        }

    def _run_log(self, event: str) -> None:
        ctx = self.ctx
        append_jsonl(self.paths.runs, {
            "event": event, "run_id": self.run_id, "time_ms": now_ms(), "time_utc": iso_utc(now_ms()),
            "started_ms": self.started_ms, "pid": os.getpid(), "version": __version__,
            "raw_lines_by_type": dict(ctx.raw.lines_written), "raw_bytes_by_type": dict(ctx.raw.bytes_written),
            "rows_by_collector": {c.name: sum(c.rows.values()) for c in self.collectors},
            "gaps_opened": ctx.gaps.opened,
            "gaps_closed": ctx.gaps.closed,
            "gaps_open_now": sum(1 for c in self.collectors for t in c.trackers.values() if t.is_open),
            "collector_restarts": dict(self._restarts),
        })

    async def _housekeeping(self) -> None:
        mon = self.config.section("monitor")
        status_every = float(mon.get("status_write_interval_s", 15))
        runlog_every = float(mon.get("run_log_interval_s", 300))
        last_runlog = asyncio.get_running_loop().time()
        while not self.stop.is_set():
            try:
                write_json_atomic(self.paths.status, self.status())
                self.ctx.raw.sync()
                if asyncio.get_running_loop().time() - last_runlog >= runlog_every:
                    self._run_log("progress")
                    last_runlog = asyncio.get_running_loop().time()
            except OSError as e:
                log.error("housekeeping write failed: %s", e)
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=status_every)
            except asyncio.TimeoutError:
                pass

    async def run(self, duration_s: float | None = None, install_signals: bool = True) -> dict[str, Any]:
        self.paths.ensure()
        self.started_ms = now_ms()
        loop = asyncio.get_running_loop()
        if install_signals:
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    loop.add_signal_handler(sig, self.stop.set)
                except (NotImplementedError, RuntimeError):
                    pass
        connector = aiohttp.TCPConnector(limit=20, ttl_dns_cache=300)
        async with aiohttp.ClientSession(connector=connector, trust_env=True) as session:
            self._build(session)
            log.info("recorder %s started: run_id=%s data_dir=%s collectors=%s skipped=%s", __version__,
                     self.run_id, self.paths.root, [c.name for c in self.collectors], self.skipped)
            self._run_log("start")
            if self.config.section("notify").get("notify_on_start", True):
                await asyncio.to_thread(
                    self.ctx.notifier.send, "info", "錄製程式已啟動",
                    f"啟動時間 {iso_utc(self.started_ms)}。若你沒有手動啟動，代表它剛剛被系統自動重啟。\n"
                    f"啟用中的來源：{', '.join(c.name for c in self.collectors)}")
            tasks = [asyncio.ensure_future(self._supervise(c)) for c in self.collectors]
            tasks.append(asyncio.ensure_future(self._housekeeping()))
            try:
                if duration_s is None:
                    await self.stop.wait()
                else:
                    try:
                        await asyncio.wait_for(self.stop.wait(), timeout=duration_s)
                    except asyncio.TimeoutError:
                        pass
            finally:
                self.stop.set()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                final = self.status()
                try:
                    write_json_atomic(self.paths.status, final)
                    self._run_log("stop")
                finally:
                    self.ctx.raw.close()
                log.info("recorder stopped: run_id=%s", self.run_id)
        return final
