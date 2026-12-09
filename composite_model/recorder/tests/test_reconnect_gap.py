"""Scaled-down version of acceptance item 2: cut the connection, prove automatic
recovery and a correct gap-list entry (start/end in integer ms + reason)."""
import asyncio
import json

from conftest import run_recorder
from qz_recorder.storage import GapLog, iter_raw_records, load_gaps
from qz_recorder.timeutil import now_ms, utc_date_str


def _gaps(run, data_type, key=None):
    return [g for g in load_gaps(run.paths.gaps) if g["data_type"] == data_type and (key is None or g["key"] == key)]


def _recv_times(run, data_type, symbol):
    date = utc_date_str(run.started_ms)
    return [r["recv_time_ms"] for r in iter_raw_records(run.paths.raw, data_type, date)
            if r["meta"].get("symbol") == symbol]


def test_network_cut_is_recovered_and_logged_as_gap(tmp_path):
    OUTAGE_S = 1.5

    async def during(mock, app):
        await asyncio.sleep(1.5)
        return await mock.outage(OUTAGE_S)          # every connection dropped, new ones refused

    run = run_recorder(tmp_path, duration_s=5.5, during=during)
    cut_start, cut_end = run.extra

    for symbol in ("BTCUSDT", "ETHUSDT"):
        gaps = _gaps(run, "binance_orderbook", symbol)
        assert len(gaps) == 1, f"exactly one gap expected, got {gaps}"
        g = gaps[0]
        assert isinstance(g["start_ms"], int) and isinstance(g["end_ms"], int)
        # start = last good message just before the cut; end = first message after reconnecting
        assert cut_start - 300 <= g["start_ms"] <= cut_start + 100
        assert cut_end <= g["end_ms"] <= cut_end + 1500
        assert g["duration_ms"] == g["end_ms"] - g["start_ms"] >= OUTAGE_S * 1000
        assert g["reason"].startswith(("disconnect", "connect_failed"))
        assert g["failed_attempts"] >= 2, "it kept retrying during the outage"

        times = _recv_times(run, "binance_orderbook", symbol)
        assert not [t for t in times if g["start_ms"] < t < g["end_ms"]], "no data can exist inside the gap"
        assert [t for t in times if t <= g["start_ms"]], "data before the cut"
        assert len([t for t in times if t >= g["end_ms"]]) >= 3, "recording resumed by itself after the cut"

    for symbol in ("BTCUSDT", "ETHUSDT"):
        gaps = _gaps(run, "binance_liquidations", symbol)
        assert len(gaps) == 1
        assert cut_start - 600 <= gaps[0]["start_ms"] <= cut_start + 100
        assert cut_end <= gaps[0]["end_ms"] <= cut_end + 1500

    # REST sources: gap from the last good poll to the first good poll after the outage
    for data_type in ("binance_open_interest", "okx_open_interest"):
        for symbol in ("BTCUSDT", "ETHUSDT"):
            (g,) = _gaps(run, data_type, symbol)
            assert g["start_ms"] <= cut_start + 50 and cut_end <= g["end_ms"] <= cut_end + 1000

    st = run.status["collectors"]
    assert st["binance_orderbook"]["connects"] >= 2 and st["binance_liquidations"]["connects"] >= 2
    assert all(g["end_ms"] is not None for g in load_gaps(run.paths.gaps)), "all gaps closed after recovery"


def test_single_rest_endpoint_failure_only_affects_that_source(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.0)
        mock.http_fail.add("/fapi/v1/openInterest")
        await asyncio.sleep(1.0)
        mock.http_fail.clear()

    run = run_recorder(tmp_path, duration_s=3.5, during=during)
    gaps = load_gaps(run.paths.gaps)
    assert {g["data_type"] for g in gaps} == {"binance_open_interest"}
    assert all("HTTP 500" in g["reason"] and g["end_ms"] for g in gaps)


def test_silent_stream_is_detected_and_reconnected(tmp_path):
    """Connection stays open but data stops (the failure mode of Binance's retired URLs)."""
    async def during(mock, app):
        await asyncio.sleep(1.0)
        mock.mute_public = True
        await asyncio.sleep(1.6)                    # > no_data_timeout_s (1.0 in the test config)
        mock.mute_public = False

    run = run_recorder(tmp_path, duration_s=4.5, during=during)
    gaps = _gaps(run, "binance_orderbook")
    assert gaps and all(g["reason"].startswith("stale_stream") for g in gaps[:2])
    assert all(g["end_ms"] for g in gaps)
    assert run.status["collectors"]["binance_orderbook"]["connects"] >= 2
    assert _gaps(run, "binance_open_interest") == []


def test_restart_downtime_becomes_a_gap(tmp_path):
    """Program stopped (crash / reboot) and started again: the downtime is in the gap list."""
    run1 = run_recorder(tmp_path, duration_s=1.5)
    last_before = max(_recv_times(run1, "binance_orderbook", "BTCUSDT"))
    import time
    time.sleep(1.2)
    run2 = run_recorder(tmp_path, duration_s=1.5)
    first_after = min(t for t in _recv_times(run2, "binance_orderbook", "BTCUSDT") if t > last_before)
    (g,) = _gaps(run2, "binance_orderbook", "BTCUSDT")
    assert g["reason"].startswith("process_restart")
    assert g["start_ms"] == last_before
    assert run2.started_ms <= g["end_ms"] <= first_after
    assert g["duration_ms"] >= 1200


def test_gap_left_open_by_a_crash_is_closed_by_the_next_run(tmp_path):
    from qz_recorder.config import Paths
    paths = Paths(tmp_path)
    paths.ensure()
    t0 = now_ms() - 60_000
    gid = GapLog(paths.gaps).open("binance_orderbook", "BTCUSDT", t0, "disconnect: connection closed (code=1006)")
    run = run_recorder(tmp_path, duration_s=1.2)
    gaps = _gaps(run, "binance_orderbook", "BTCUSDT")
    assert len(gaps) == 1 and gaps[0]["gap_id"] == gid
    assert gaps[0]["start_ms"] == t0 and gaps[0]["end_ms"] >= run.started_ms
    lines = [json.loads(x) for x in paths.gaps.read_text().splitlines()]
    assert lines[0]["event"] == "open", "the original open event is still there (append-only)"


def test_dead_connection_without_any_traffic_is_detected_by_heartbeat(tmp_path):
    """Liquidations can be silent for hours, so a dead link must be caught by ping/pong alone."""
    async def during(mock, app):
        await asyncio.sleep(1.0)
        mock.blackhole_market = True
        t_dead = now_ms()
        for ws in list(mock._ws):                   # drop current connections; the next one is a black hole
            if ws._req.path.startswith("/market"):
                ws._req.transport.abort()
        await asyncio.sleep(2.0)                    # heartbeat_s = 0.5 in the test config
        mock.blackhole_market = False
        return t_dead

    run = run_recorder(tmp_path, duration_s=5.5, during=during)
    t_dead = run.extra
    gaps = _gaps(run, "binance_liquidations", "BTCUSDT")
    assert len(gaps) >= 2, "first the drop, then the black-hole connection that never answered a ping"
    assert gaps[0]["start_ms"] <= t_dead + 100
    assert any("websocket error" in g["reason"] or "closed" in g["reason"] for g in gaps[1:])
    assert all(g["end_ms"] for g in gaps), "recovered once a healthy connection was available again"
    assert run.status["collectors"]["binance_liquidations"]["connects"] >= 3
    assert _gaps(run, "binance_orderbook") == [], "the other stream was not affected"
    after = [t for t in _recv_times(run, "binance_liquidations", "BTCUSDT") if t > gaps[-1]["end_ms"]]
    assert after, "liquidations are recorded again after recovery"
