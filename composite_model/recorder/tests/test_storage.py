"""Raw storage rules: append-only, exact text, integer UTC ms, split by date; gap list."""
import json

import pytest

from qz_recorder.maintenance import compress_raw_file
from qz_recorder.storage import (GapLog, GapTracker, RawWriter, iter_raw_lines, iter_raw_records, load_gaps,
                                 raw_files_for, read_raw_bytes)

DAY1 = 1_796_774_400_000  # 2026-12-09T00:00:00Z
DAY2 = DAY1 + 86_400_000


def test_raw_is_append_only_and_never_rewritten(tmp_path):
    w1 = RawWriter(tmp_path)
    for i in range(3):
        w1.write("binance_open_interest", "BTCUSDT", DAY1 + i, f'{{"n":{i}}}')
    w1.close()
    path = w1.path_for("binance_open_interest", "BTCUSDT", "2026-12-09")
    before = path.read_bytes()

    w2 = RawWriter(tmp_path)                     # = the recorder restarting
    for i in range(3, 5):
        w2.write("binance_open_interest", "BTCUSDT", DAY1 + i, f'{{"n":{i}}}')
    w2.close()
    after = path.read_bytes()

    assert after.startswith(before), "earlier raw bytes were modified"
    assert len(after) > len(before)
    recs = list(iter_raw_lines(path))
    assert [json.loads(r["raw"])["n"] for r in recs] == [0, 1, 2, 3, 4]
    assert all(isinstance(r["recv_time_ms"], int) for r in recs)


def test_raw_text_is_kept_exactly_as_received(tmp_path):
    odd = '{"price": 1.0,   "qty":"0.100" ,"note":"é 中文 \\u00e9", "big":12345678901234567890}'
    w = RawWriter(tmp_path)
    w.write("x", "k", DAY1, odd)
    w.write("x", "k", DAY1 + 1, b"\xff\xfe not utf8")
    w.close()
    recs = list(iter_raw_records(tmp_path, "x", "2026-12-09"))
    assert recs[0]["raw"] == odd
    assert recs[1]["meta"]["raw_encoding"] == "base64"


def test_receive_time_must_be_integer_ms(tmp_path):
    w = RawWriter(tmp_path)
    with pytest.raises(TypeError):
        w.write("x", "k", 1796774400.123, "{}")
    w.close()


def test_files_split_by_type_key_and_utc_date(tmp_path):
    w = RawWriter(tmp_path)
    w.write("binance_orderbook", "BTCUSDT", DAY2 - 1, "a")     # 23:59:59.999
    w.write("binance_orderbook", "BTCUSDT", DAY2, "b")         # 00:00:00.000 next day
    w.write("binance_orderbook", "ETHUSDT", DAY2, "c")
    w.close()
    names = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.jsonl"))
    assert names == ["binance_orderbook/BTCUSDT/2026-12-09.jsonl", "binance_orderbook/BTCUSDT/2026-12-10.jsonl",
                     "binance_orderbook/ETHUSDT/2026-12-10.jsonl"]


def test_compression_is_verified_and_never_overwrites(tmp_path):
    w = RawWriter(tmp_path)
    for i in range(500):
        w.write("t", "k", DAY1 + i, json.dumps({"i": i, "pad": "x" * 50}))
    w.close()
    plain = w.path_for("t", "k", "2026-12-09")
    original = plain.read_bytes()
    z1 = compress_raw_file(plain, archive_log=tmp_path / "archive.jsonl")
    assert z1.name == "2026-12-09.jsonl.zst" and not plain.exists()
    assert read_raw_bytes(z1) == original, "compressed copy differs from the original"
    assert z1.stat().st_size < len(original)
    z1_bytes = z1.read_bytes()

    # late lines for the same date (e.g. clock stepped back): must NOT replace the archive
    w = RawWriter(tmp_path)
    w.write("t", "k", DAY1 + 999, '{"late":true}')
    w.close()
    z2 = compress_raw_file(plain)
    assert z2.name == "2026-12-09.part2.jsonl.zst"
    assert z1.read_bytes() == z1_bytes
    assert len(raw_files_for(tmp_path, "t", "2026-12-09")) == 2
    assert len(list(iter_raw_records(tmp_path, "t", "2026-12-09"))) == 501
    log = [json.loads(x) for x in (tmp_path / "archive.jsonl").read_text().splitlines()]
    assert log[0]["lines"] == 500 and len(log[0]["sha256"]) == 64


def test_half_written_last_line_is_ignored(tmp_path):
    w = RawWriter(tmp_path)
    w.write("t", "k", DAY1, "{}")
    w.close()
    p = w.path_for("t", "k", "2026-12-09")
    with open(p, "ab") as fh:
        fh.write(b'{"recv_time_ms": 17967744')          # crash in the middle of a write
    assert len(list(iter_raw_lines(p))) == 1


def test_gap_list_open_close_and_adopt(tmp_path):
    gl = GapLog(tmp_path / "gaps.jsonl")
    t = GapTracker(gl, "binance_orderbook", "BTCUSDT")
    t.fail(1000, "disconnect")
    t.fail(1000, "disconnect")                     # same outage, second failed attempt
    assert load_gaps(gl.path)[0]["end_ms"] is None  # evidence exists while the gap is still open
    g = t.ok(6000)
    assert g["end_ms"] == 6000
    assert t.ok(7000) is None
    gaps = load_gaps(gl.path)
    assert len(gaps) == 1
    assert gaps[0] | {"detected_ms": 0} == {
        "gap_id": gaps[0]["gap_id"], "data_type": "binance_orderbook", "key": "BTCUSDT", "start_ms": 1000,
        "end_ms": 6000, "duration_ms": 5000, "reason": "disconnect", "failed_attempts": 2, "detected_ms": 0}

    # a gap left open by a crashed run is continued (same id), not duplicated
    t2 = GapTracker(gl, "x", "k")
    t2.fail(100, "disconnect")
    t3 = GapTracker(GapLog(gl.path), "x", "k")
    leftover = [g for g in load_gaps(gl.path) if g["end_ms"] is None][0]
    t3.adopt(leftover)
    t3.ok(900)
    gaps = [g for g in load_gaps(gl.path) if g["data_type"] == "x"]
    assert len(gaps) == 1 and gaps[0]["start_ms"] == 100 and gaps[0]["end_ms"] == 900
    assert "restarted" in gaps[0]["reason"]
