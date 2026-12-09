"""Shared test helpers. No test needs the internet: everything talks to tests/mock_servers.py."""
from __future__ import annotations

import asyncio
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mock_servers import MockExchange, make_config  # noqa: E402

from qz_recorder.app import RecorderApp  # noqa: E402
from qz_recorder.config import Config, Paths, _deep_merge  # noqa: E402


class RunResult:
    def __init__(self, mock, config, status, started_ms, extra=None):
        self.mock = mock
        self.config = config
        self.paths = Paths(config.data_dir)
        self.status = status
        self.started_ms = started_ms
        self.extra = extra


def run_recorder(data_dir, duration_s=2.5, during=None, config_patch=None, mock_kwargs=None, env=None,
                 before=None) -> RunResult:
    """Start the mock + the recorder in one event loop, run ``during(mock, app)``, stop, return results."""

    async def scenario():
        mock = await MockExchange(**{"depth_interval_s": 0.05, "liq_interval_s": 0.15, **(mock_kwargs or {})}).start()
        try:
            if before:
                before(mock)
            cfg = _deep_merge(make_config(mock, str(data_dir)), copy.deepcopy(config_patch or {}))
            config = Config(cfg)
            app = RecorderApp(config, env=env or {})
            task = asyncio.ensure_future(app.run(duration_s=duration_s, install_signals=False))
            extra = None
            if during:
                extra = await during(mock, app)
            status = await task
            return RunResult(mock, config, status, app.started_ms, extra)
        finally:
            await mock.stop()

    return asyncio.run(scenario())
