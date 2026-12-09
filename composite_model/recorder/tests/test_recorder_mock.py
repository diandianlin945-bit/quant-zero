"""All 8 A-stage sources recorded from the local mock servers (no internet)."""
import json

import pytest

from conftest import run_recorder
from qz_recorder.storage import iter_raw_records, list_raw_dates, load_gaps, read_json
from qz_recorder.timeutil import now_ms, utc_date_str

EXPECTED_TYPES = {
    "binance_orderbook", "binance_liquidations", "binance_open_interest", "binance_long_short_ratio",
    "okx_open_interest", "announcements", "stablecoin_supply", "hyperliquid_overview",
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = run_recorder(tmp_path_factory.mktemp("data"), duration_s=3.0)
    r.ended_ms = now_ms()
    return r


def _records(run, data_type):
    out = []
    for d in sorted(list_raw_dates(run.paths.raw).get(data_type, [])):
        out.extend(iter_raw_records(run.paths.raw, data_type, d))
    return out


def test_every_source_in_the_spec_table_is_recorded(run):
    found = set(list_raw_dates(run.paths.raw))
    assert found == EXPECTED_TYPES
    for t in EXPECTED_TYPES:
        assert len(_records(run, t)) >= 1, t


def test_every_record_has_integer_utc_ms_receive_time(run):
    for t in EXPECTED_TYPES:
        for rec in _records(run, t):
            assert isinstance(rec["recv_time_ms"], int)
            assert run.started_ms <= rec["recv_time_ms"] <= run.ended_ms
            assert rec["kind"] in ("data", "list", "heartbeat", "detail")


def test_raw_is_exactly_what_the_source_sent(run):
    sent = set(run.mock.sent_texts)
    for t in ("binance_orderbook", "binance_liquidations", "binance_open_interest", "okx_open_interest",
              "hyperliquid_overview", "stablecoin_supply", "binance_long_short_ratio"):
        recs = _records(run, t)
        assert recs and all(r["raw"] in sent for r in recs), t


def test_orderbook_one_top20_snapshot_per_interval(run):
    interval_ms = 200          # snapshot_interval_s = 0.2 in the fast test config (10 s in production)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        recs = [r for r in _records(run, "binance_orderbook") if r["meta"]["symbol"] == symbol]
        ticks = [r["meta"]["snapshot_time_ms"] for r in recs]
        assert len(recs) >= 10
        assert all(t % interval_ms == 0 for t in ticks), "snapshots are aligned to the wall clock"
        assert all(b - a == interval_ms for a, b in zip(ticks, ticks[1:])), "exactly one snapshot per interval"
        for r in recs:
            d = json.loads(r["raw"])["data"]
            assert len(d["b"]) == 20 and len(d["a"]) == 20
            assert d["s"] == symbol
            assert 0 <= r["meta"]["snapshot_time_ms"] - r["recv_time_ms"] <= 500   # newest book at the tick


def test_orderbook_does_not_store_every_stream_message(run):
    st = run.status["collectors"]["binance_orderbook"]
    stored = sum(k["rows_this_run"] for k in st["keys"].values())
    assert st["messages"] > 3 * stored


def test_long_short_ratio_three_kinds_two_symbols(run):
    kinds = {(r["meta"]["ratio_type"], r["meta"]["symbol"]) for r in _records(run, "binance_long_short_ratio")}
    assert kinds == {(k, s) for k in ("top_account", "top_position", "global_account")
                     for s in ("BTCUSDT", "ETHUSDT")}


def test_run_log_and_status_are_written(run):
    runs = [json.loads(x) for x in run.paths.runs.read_text().splitlines()]
    assert runs[0]["event"] == "start" and runs[-1]["event"] == "stop"
    assert any(r["event"] == "progress" for r in runs)
    assert set(runs[-1]["raw_lines_by_type"]) == EXPECTED_TYPES
    assert runs[-1]["gaps_open_now"] == 0
    status = read_json(run.paths.status)
    assert set(status["collectors"]) == {
        "binance_orderbook", "binance_liquidations", "binance_open_interest", "binance_long_short_ratio",
        "okx_open_interest", "okx_announcements", "binance_announcements", "defillama_stablecoins",
        "hyperliquid_overview"}
    assert load_gaps(run.paths.gaps) == [], "no gaps expected on a healthy run"


def test_b_stage_is_off_and_a_stage_runs_without_it(run):
    skipped = run.status["skipped"]
    assert set(skipped) == {"news_aggregator", "fred_macro", "x_grok", "binance_announcements_official_ws"}


def test_b_stage_enabled_without_implementation_does_not_break_a_stage(tmp_path):
    patch = {"collectors": {"news_aggregator": {"enabled": True}, "fred_macro": {"enabled": True},
                            "x_grok": {"enabled": True, "monthly_budget_usd": 20}}}
    r = run_recorder(tmp_path, duration_s=1.0, config_patch=patch, env={"FRED_API_KEY": "dummy"})
    assert "key missing" in r.status["skipped"]["news_aggregator"]
    assert "not implemented" in r.status["skipped"]["fred_macro"]
    assert "key missing" in r.status["skipped"]["x_grok"]
    assert sum(k["rows_this_run"] for k in r.status["collectors"]["binance_open_interest"]["keys"].values()) > 0


def test_files_are_split_by_type_symbol_and_date(run):
    today = utc_date_str(run.started_ms)
    assert (run.paths.raw / "binance_orderbook" / "BTCUSDT" / f"{today}.jsonl").exists()
    assert (run.paths.raw / "binance_orderbook" / "ETHUSDT" / f"{today}.jsonl").exists()
    assert (run.paths.raw / "okx_open_interest" / "ETHUSDT" / f"{today}.jsonl").exists()
