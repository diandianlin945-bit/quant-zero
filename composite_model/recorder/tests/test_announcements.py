"""Binance announcement endpoint is unofficial and firewall-protected: a block must
become a gap (never a crash, never a bypass) and must not disturb other sources."""
from conftest import run_recorder
from qz_recorder.storage import iter_raw_records, load_gaps
from qz_recorder.timeutil import utc_date_str


def test_firewall_challenge_is_logged_as_gap_and_others_keep_running(tmp_path):
    def before(mock):
        mock.binance_waf = True

    run = run_recorder(tmp_path, duration_s=2.0, before=before)
    date = utc_date_str(run.started_ms)
    gaps = load_gaps(run.paths.gaps)
    assert {(g["data_type"], g["key"]) for g in gaps} == {("announcements", "binance")}
    assert "HTTP 202" in gaps[0]["reason"] and "web firewall" in gaps[0]["reason"]
    sources = {r["meta"]["source"] for r in iter_raw_records(run.paths.raw, "announcements", date)}
    assert sources == {"okx"}
    st = run.status["collectors"]
    assert st["binance_announcements"]["state"] == "error" and st["okx_announcements"]["state"] == "ok"


def test_announcement_memory_survives_restart_no_duplicates(tmp_path):
    run1 = run_recorder(tmp_path, duration_s=1.5)
    run2 = run_recorder(tmp_path, duration_s=1.5)
    date = utc_date_str(run1.started_ms)
    details = [r for r in iter_raw_records(run2.paths.raw, "announcements", date) if r["kind"] == "detail"]
    # (the mock's OKX links contain its random port, so only the Binance ids are stable across the two runs)
    ids = [r["meta"]["id"] for r in details if r["meta"]["source"] == "binance"]
    assert len(ids) == len(set(ids)) == 3
