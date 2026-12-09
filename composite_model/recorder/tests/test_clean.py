"""raw -> clean (Parquet, zstd): required time columns, rebuildable from raw, deterministic."""
import asyncio
import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import run_recorder
from qz_recorder.clean import TRANSFORMS, build_clean, clean_path, extract_body_text, t_ls_ratio
from qz_recorder.maintenance import compress_raw_file, rebuild_clean
from qz_recorder.storage import RawWriter, iter_raw_records, raw_files_for
from qz_recorder.timeutil import utc_date_str


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    async def during(mock, app):
        await asyncio.sleep(1.5)
        from mock_servers import now_ms
        t = now_ms()
        mock.add_okx_announcement("OKX to delist XYZ", publish_ms=t - 7_200_000)
        mock.add_binance_article("Binance Will Delist XYZ", publish_ms=t - 7_200_000)
        return t

    r = run_recorder(tmp_path_factory.mktemp("data"), duration_s=3.5, during=during)
    r.date = utc_date_str(r.started_ms)
    r.results = rebuild_clean(r.config)
    return r


def _table(run, data_type) -> pa.Table:
    return pq.read_table(clean_path(run.paths.clean, data_type, run.date))


def test_one_parquet_file_per_data_type_and_date(run):
    assert {r["data_type"] for r in run.results} == set(TRANSFORMS)
    assert all(r["status"] == "ok" and r["parse_errors"] == 0 for r in run.results)
    for t in TRANSFORMS:
        assert clean_path(run.paths.clean, t, run.date).exists()


def test_every_clean_table_has_the_two_integer_ms_time_columns_and_zstd(run):
    for t in TRANSFORMS:
        f = pq.ParquetFile(clean_path(run.paths.clean, t, run.date))
        schema = f.schema_arrow
        assert schema.names[:2] == ["event_time_ms", "available_time_ms"], t
        assert schema.field("event_time_ms").type == pa.int64() and schema.field("available_time_ms").type == pa.int64()
        md = f.metadata
        assert md.num_rows > 0, t
        assert {md.row_group(0).column(i).compression for i in range(md.num_columns)} == {"ZSTD"}, t
        tb = f.read()
        assert tb["available_time_ms"].null_count == 0 and tb["event_time_ms"].null_count == 0


def test_available_time_is_our_receive_time(run):
    for t in ("binance_orderbook", "binance_open_interest", "okx_open_interest", "binance_liquidations"):
        recv = sorted(r["recv_time_ms"] for r in iter_raw_records(run.paths.raw, t, run.date))
        assert sorted(_table(run, t)["available_time_ms"].to_pylist()) == recv, t
    ob = _table(run, "binance_orderbook").to_pylist()
    assert all(r["event_time_ms"] <= r["available_time_ms"] for r in ob), "exchange event time precedes receipt"


def test_orderbook_clean_has_top20_both_sides(run):
    for r in _table(run, "binance_orderbook").to_pylist():
        assert r["n_bids"] == 20 and r["n_asks"] == 20
        assert len(r["bid_prices"]) == len(r["bid_qtys"]) == len(r["ask_prices"]) == len(r["ask_qtys"]) == 20
        assert r["best_bid"] == r["bid_prices"][0] == max(r["bid_prices"])
        assert r["best_ask"] == r["ask_prices"][0] == min(r["ask_prices"])
        assert r["best_bid"] < r["mid"] < r["best_ask"]
        assert r["symbol"] in ("BTCUSDT", "ETHUSDT")


def test_clean_can_be_deleted_and_rebuilt_identically_from_raw(run):
    before = {t: _table(run, t) for t in TRANSFORMS}
    before_bytes = {t: clean_path(run.paths.clean, t, run.date).read_bytes() for t in TRANSFORMS}
    shutil.rmtree(run.paths.clean)
    rebuild_clean(run.config)
    for t in TRANSFORMS:
        assert _table(run, t).equals(before[t]), t
        assert clean_path(run.paths.clean, t, run.date).read_bytes() == before_bytes[t], t


def test_rebuild_from_compressed_raw_gives_the_same_tables(run, tmp_path):
    work = tmp_path / "copy"
    shutil.copytree(run.paths.raw, work / "raw")
    for t in TRANSFORMS:
        for p in raw_files_for(work / "raw", t, run.date):
            compress_raw_file(p)
        assert all(p.name.endswith(".zst") for p in raw_files_for(work / "raw", t, run.date))
        build_clean(work / "raw", work / "clean", t, run.date)
        assert pq.read_table(clean_path(work / "clean", t, run.date)).equals(_table(run, t)), t


def test_announcements_use_our_receive_time_not_the_publish_time(run):
    rows = _table(run, "announcements").to_pylist()
    added_at = run.extra
    for src, title in (("okx", "OKX to delist XYZ"), ("binance", "Binance Will Delist XYZ")):
        (r,) = [x for x in rows if x["source"] == src and x["title"] == title]
        assert r["claimed_publish_time_ms"] < added_at - 7_000_000          # exchange says "2 hours ago"
        assert added_at <= r["available_time_ms"] <= added_at + 1500         # we only saw it now
        assert r["event_time_ms"] == r["available_time_ms"]
        assert r["prev_poll_time_ms"] <= r["available_time_ms"]
        assert r["baseline"] is False
        assert r["body_status"] == "ok" and r["body_available_time_ms"] >= r["available_time_ms"]
        assert r["url"].startswith("http")
    okx_new = [x for x in rows if x["title"] == "OKX to delist XYZ"][0]
    assert "Dear users" in okx_new["body"] and "Trading opens at 08:00 UTC & more." in okx_new["body"]
    assert "ignore me" not in okx_new["body"] and "Menu Login" not in okx_new["body"]
    bn_new = [x for x in rows if x["title"] == "Binance Will Delist XYZ"][0]
    assert "Fellow Binancians" in bn_new["body"] and "Details follow." in bn_new["body"]
    # announcements that already existed when we started are flagged, their timing is not meaningful
    old = [x for x in rows if x["title"].endswith(("#0", "#1", "#2"))]
    assert len(old) == 6 and all(x["baseline"] for x in old)
    assert len(rows) == 8, "each announcement appears exactly once"


def test_announcement_polls_store_heartbeats_instead_of_duplicate_lists(run):
    recs = [r for r in iter_raw_records(run.paths.raw, "announcements", run.date) if r["meta"]["source"] == "okx"]
    kinds = [r["kind"] for r in recs]
    assert kinds.count("list") == 2, "full list stored only when it changed (start + 1 new announcement)"
    assert kinds.count("heartbeat") >= 5 and kinds.count("detail") == 4


def test_long_short_ratio_keeps_first_time_each_bar_was_seen(run):
    rows = _table(run, "binance_long_short_ratio").to_pylist()
    keys = [(r["ratio_type"], r["symbol"], r["event_time_ms"]) for r in rows]
    assert len(keys) == len(set(keys)) == 3 * 2 * 12
    first_recv = min(r["recv_time_ms"] for r in iter_raw_records(run.paths.raw, "binance_long_short_ratio", run.date))
    assert all(r["available_time_ms"] <= first_recv + 1000 and r["times_seen"] >= 2 for r in rows)
    assert all(0 < r["long_share"] < 1 and abs(r["long_share"] + r["short_share"] - 1) < 1e-3 for r in rows)


def test_long_short_ratio_bar_seen_yesterday_is_not_repeated_today():
    def rec(recv, bars):
        return {"recv_time_ms": recv, "kind": "data",
                "meta": {"ratio_type": "top_account", "symbol": "BTCUSDT", "period": "5m"},
                "raw": json.dumps([{"symbol": "BTCUSDT", "longShortRatio": v, "longAccount": "0.6",
                                    "shortAccount": "0.4", "timestamp": str(ts)} for ts, v in bars])}
    yesterday = [rec(1000, [(100, "1.5"), (200, "1.6")])]
    today = [rec(5000, [(200, "1.6"), (300, "1.7")]), rec(6000, [(300, "1.75"), (400, "1.8")])]
    rows, errors = t_ls_ratio(today, yesterday)
    assert errors == 0
    assert [(r["event_time_ms"], r["available_time_ms"], r["long_short_ratio"]) for r in rows] == \
        [(300, 5000, 1.7), (400, 6000, 1.8)]
    assert rows[0]["value_changed_later"] is True and rows[1]["value_changed_later"] is False


def test_hyperliquid_and_stablecoin_tables(run):
    hl = _table(run, "hyperliquid_overview").to_pylist()
    assert {r["coin"] for r in hl} == {"BTC", "ETH", "SOL"}
    btc = [r for r in hl if r["coin"] == "BTC"][0]
    assert btc["open_interest_usd"] == pytest.approx(btc["open_interest"] * btc["mark_px"])
    assert btc["funding"] == pytest.approx(0.0000125)
    sc = _table(run, "stablecoin_supply").to_pylist()
    usdt = [r for r in sc if r["symbol"] == "USDT"][0]
    eurc = [r for r in sc if r["symbol"] == "EURC"][0]
    assert usdt["circulating"] == pytest.approx(1.86e11) and usdt["peg_type"] == "peggedUSD"
    assert eurc["circulating"] == pytest.approx(2.5e8) and eurc["peg_type"] == "peggedEUR"


def test_damaged_raw_lines_are_counted_not_fatal(tmp_path):
    w = RawWriter(tmp_path / "raw")
    w.write("binance_open_interest", "BTCUSDT", 1_796_774_400_000,
            '{"openInterest":"10659.509","symbol":"BTCUSDT","time":1796774399000}')
    w.write("binance_open_interest", "BTCUSDT", 1_796_774_460_000, "<html>502 Bad Gateway</html>")
    w.close()
    r = build_clean(tmp_path / "raw", tmp_path / "clean", "binance_open_interest", "2026-12-09")
    assert r["rows"] == 1 and r["parse_errors"] == 1 and r["raw_lines"] == 2
    md = pq.read_schema(r["path"]).metadata
    assert md[b"parse_errors"] == b"1"


def test_body_extraction_handles_html_and_json():
    assert extract_body_text("<html><body><p>Hello</p><script>x()</script><p>World</p></body></html>") == "Hello\nWorld"
    assert extract_body_text(json.dumps({"data": {"body": "<p>A &amp; B</p>"}})) == "A & B"
    assert extract_body_text(json.dumps({"data": None})) == ""
