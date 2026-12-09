"""Daily job: compress finished raw, build clean, write the daily summary, check the disk."""
import asyncio
import json
from collections import namedtuple

import pytest

from conftest import run_recorder
from qz_recorder.clean import TRANSFORMS, clean_path
from qz_recorder.maintenance import daily_job
from qz_recorder.notifier import Notifier
from qz_recorder.storage import iter_raw_records, raw_files_for, read_raw_bytes
from qz_recorder.timeutil import add_days, utc_date_str

DU = namedtuple("DU", "total used free")


@pytest.fixture()
def run(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.0)
        await mock.outage(0.8)

    r = run_recorder(tmp_path, duration_s=3.5, during=during)
    r.date = utc_date_str(r.started_ms)
    return r


def test_daily_job_compresses_cleans_and_summarises(run):
    plain_before = {str(p): p.read_bytes() for t in TRANSFORMS for p in raw_files_for(run.paths.raw, t, run.date)}
    assert plain_before and all(k.endswith(".jsonl") for k in plain_before)
    notifier = Notifier(run.paths.notifications, env={})

    # "tomorrow": the recorded day is finished, so it is archived and summarised
    summary = daily_job(run.config, notifier, today=add_days(run.date, 1), disk_usage_fn=lambda p: DU(1000, 400, 600))

    # 1) raw compressed, byte-identical, nothing left uncompressed
    for path, original in plain_before.items():
        assert read_raw_bytes(type(run.paths.raw)(path + ".zst")) == original
    assert not list(run.paths.raw.rglob("*.jsonl"))
    # 2) clean built for every data type
    for t in TRANSFORMS:
        assert clean_path(run.paths.clean, t, run.date).exists(), t
    # 3) summary: rows per data type, gap count, disk usage
    assert summary["date"] == run.date
    assert set(summary["data_types"]) == set(TRANSFORMS)
    for t, v in summary["data_types"].items():
        assert v["raw_lines"] == len(list(iter_raw_records(run.paths.raw, t, run.date))) > 0
        assert v["clean_rows"] > 0
    for t in ("binance_orderbook", "binance_liquidations", "binance_open_interest", "okx_open_interest"):
        v = summary["data_types"][t]
        assert v["gap_count"] == 2 and v["gap_total_seconds"] >= 1.6, t     # 2 symbols x 1 outage of 0.8 s
    assert summary["gap_count_total"] >= 8
    disk = summary["disk"]
    assert disk["filesystem_used_percent"] == 40.0 and disk["data_dir_bytes"] >= disk["raw_bytes"] > 0
    saved = json.loads((run.paths.daily_summary / f"{run.date}.json").read_text())
    assert saved["data_types"]["binance_orderbook"]["raw_lines"] == summary["data_types"]["binance_orderbook"]["raw_lines"]
    notes = [json.loads(x) for x in run.paths.notifications.read_text().splitlines()]
    assert len(notes) == 1 and "每日摘要" in notes[0]["title"] and "binance_orderbook" in notes[0]["text"]
    arch = [json.loads(x) for x in run.paths.archive_log.read_text().splitlines()]
    assert len(arch) == len(plain_before) and all(a["zst_bytes"] < a["raw_bytes"] for a in arch if a["raw_bytes"] > 2000)


def test_daily_job_is_idempotent_and_skips_the_day_still_being_written(run):
    notifier = Notifier(run.paths.notifications, env={})
    daily_job(run.config, notifier, today=run.date, disk_usage_fn=lambda p: DU(1000, 400, 600))
    assert not list(run.paths.raw.rglob("*.zst")), "today's files are still being written - leave them alone"
    tomorrow = add_days(run.date, 1)
    s1 = daily_job(run.config, notifier, today=tomorrow, disk_usage_fn=lambda p: DU(1000, 400, 600))
    files = {p: p.read_bytes() for p in run.paths.raw.rglob("*") if p.is_file()}
    s2 = daily_job(run.config, notifier, today=tomorrow, disk_usage_fn=lambda p: DU(1000, 400, 600))
    assert {p: p.read_bytes() for p in run.paths.raw.rglob("*") if p.is_file()} == files
    assert s2["actions"] == {"clean_built": 0, "raw_files_compressed": 0, "errors": []}
    assert s1["data_types"]["binance_open_interest"]["raw_lines"] == s2["data_types"]["binance_open_interest"]["raw_lines"]


def test_daily_job_warns_when_disk_is_above_70_percent(run):
    notifier = Notifier(run.paths.notifications, env={})
    daily_job(run.config, notifier, today=add_days(run.date, 1), disk_usage_fn=lambda p: DU(1000, 720, 280))
    notes = [json.loads(x) for x in run.paths.notifications.read_text().splitlines()]
    assert [n["level"] for n in notes] == ["info", "warning"] and "72.0%" in notes[1]["title"]
