"""Acceptance tooling (against the mock) and static checks of the deployment package."""
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import ROOT, run_recorder
from qz_recorder import acceptance, crosscheck
from qz_recorder.config import DEFAULTS, Config
from qz_recorder.maintenance import daily_job
from qz_recorder.notifier import Notifier
from qz_recorder.storage import load_gaps
from qz_recorder.timeutil import add_days, utc_date_str

DEPLOY = ROOT / "deploy"


# ---- acceptance item 2: verdict on a network cut --------------------------------------------
def test_network_cut_verdict_passes_on_real_recovery_and_fails_without_gap(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.2)
        return await mock.outage(1.2)

    run = run_recorder(tmp_path, duration_s=4.5, during=during)
    cut_start, cut_end = run.extra
    expected = {t: ["BTCUSDT", "ETHUSDT"] for t in ("binance_orderbook", "binance_liquidations",
                                                    "binance_open_interest", "okx_open_interest")}
    gaps = load_gaps(run.paths.gaps)
    v = acceptance.verify_network_cut(gaps, cut_start, cut_end, expected)
    assert v["passed"], v["rows"]
    assert "通過" in acceptance.render_network_cut(v)
    # wrong window => must fail (the check is not a rubber stamp)
    v2 = acceptance.verify_network_cut(gaps, cut_start + 3_600_000, cut_end + 3_600_000, expected)
    assert not v2["passed"]
    still_open = [dict(g, end_ms=None) for g in gaps]
    assert not acceptance.verify_network_cut(still_open, cut_start, cut_end, expected)["passed"]


# ---- acceptance items 1 + 4: report -------------------------------------------------------
def test_acceptance_report_contains_gaps_summaries_disk_and_resources(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.0)
        await mock.outage(0.6)

    run = run_recorder(tmp_path, duration_s=3.0, during=during)
    date = utc_date_str(run.started_ms)
    daily_job(run.config, Notifier(run.paths.notifications, env={}), today=add_days(date, 1))
    r = acceptance.collect(run.config, since_hours=72)
    assert r["gaps"] and r["summaries"] and r["rows"]["binance_orderbook"][date] > 0
    assert r["archive_by_day"][date]["zst_bytes"] > 0 and r["disk"]["data_dir_bytes"] > 0
    md = acceptance.render_markdown(r)
    for needle in ("缺口清單", "每日摘要", "實際磁碟成長", "實際資源用量", "binance_orderbook", "平均每天成長"):
        assert needle in md

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(run.config.data), encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "acceptance_report.py"), "-c", str(cfg_file)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "錄製驗收報告" in out.stdout and list((run.paths.logs / "acceptance").glob("acceptance_report_*.md"))


# ---- acceptance item 3: order book cross-check ------------------------------------------------
def test_crosscheck_math():
    assert crosscheck.check_against_candle(100.0, 99.0, 101.0, 0.1) == (True, 0.0)
    ok, dist = crosscheck.check_against_candle(102.0, 99.0, 101.0, 0.1)
    assert not ok and dist == pytest.approx(99.0099, rel=1e-3)
    rec = {"mid": 100.05, "bids": [(100.0, 1), (99.9, 1)], "asks": [(100.1, 1), (100.2, 1)]}
    c = crosscheck.compare_books(rec, [["100.0", "2"], ["99.8", "1"]], [["100.1", "1"], ["100.3", "1"]])
    assert c["mid_diff_bps"] == pytest.approx(0.0) and c["bid_levels_in_common"] == 1 and c["ask_levels_in_common"] == 1


def test_crosscheck_history_and_live_modes_against_mock(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.2)
        live = await crosscheck.live_check(app.config, n=2, max_mid_diff_bps=50)
        hist = await crosscheck.history_check(app.config, n=10, seed=1)
        return live, hist

    run = run_recorder(tmp_path, duration_s=3.0, during=during)
    live, hist = run.extra
    assert hist["checked"] == 10 and hist["passed"], hist["rows"]
    assert {r["symbol"] for r in hist["rows"]} <= {"BTCUSDT", "ETHUSDT"}
    assert live["checked"] == 2 and live["passed"], live["rows"]
    assert all(r["time_apart_ms"] < 1000 for r in live["rows"])
    assert "通過" in crosscheck.render(hist) and "/20" in crosscheck.render(live)


def test_crosscheck_reports_failure_when_prices_disagree(tmp_path):
    async def during(mock, app):
        await asyncio.sleep(1.0)
        mock.candle_bias = 1.02               # the "other source" now says prices were 2 % away
        return await crosscheck.history_check(app.config, n=4, seed=2)

    run = run_recorder(tmp_path, duration_s=1.6, during=during)
    assert run.extra["checked"] == 4 and not run.extra["passed"]


def test_preflight_script_against_mock(tmp_path):
    async def during(mock, app):
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(yaml.safe_dump(app.config.data), encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "scripts" / "preflight_check.py"), "-c", str(cfg_file), "--skip-host",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={k: v for k, v in os.environ.items() if "proxy" not in k.lower()})
        out, err = await proc.communicate()
        return proc.returncode, out.decode(), err.decode()

    run = run_recorder(tmp_path / "d", duration_s=1.0, during=during)
    code, out, err = run.extra
    assert code == 0, out + err
    assert out.count("[OK]") == 11 and "全部來源都連得到" in out and "相差約" in out


# ---- deployment package -------------------------------------------------------------------------
def test_systemd_unit_has_restart_and_resource_limits():
    unit = (DEPLOY / "composite-recorder.service").read_text()
    for directive in ("Restart=always", "MemoryMax=", "CPUQuota=", "Nice=", "IOSchedulingClass=",
                      "User=qzrecorder", "ReadWritePaths=/var/lib/composite-recorder", "NoNewPrivileges=true"):
        assert re.search(rf"^{re.escape(directive)}", unit, re.M), directive
    assert "run --config /etc/composite-recorder/config.yaml" in unit
    for name in ("composite-recorder-selfcheck", "composite-recorder-daily"):
        svc = (DEPLOY / f"{name}.service").read_text()
        assert "Type=oneshot" in svc and "MemoryMax=" in svc and "CPUQuota=" in svc and "Nice=" in svc
        assert "OnCalendar=" in (DEPLOY / f"{name}.timer").read_text()
    assert "*:07:00" in (DEPLOY / "composite-recorder-selfcheck.timer").read_text(), "hourly"


def test_install_script_never_starts_anything_unless_asked_and_uninstall_keeps_data():
    install = (DEPLOY / "install.sh").read_text()
    assert subprocess.run(["bash", "-n", str(DEPLOY / "install.sh")]).returncode == 0
    assert subprocess.run(["bash", "-n", str(DEPLOY / "uninstall.sh")]).returncode == 0
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "network_cut_test.sh")]).returncode == 0
    starts = [ln for ln in install.splitlines() if "systemctl" in ln and ("start" in ln or "--now" in ln)
              and not ln.lstrip().startswith(("#", "sudo systemctl"))]
    assert len(starts) == 1
    assert install.index("if [[ $START -eq 1 ]]") < install.index(starts[0])
    uninstall = (DEPLOY / "uninstall.sh").read_text()
    assert "--purge-data" in uninstall and 'read -r -p' in uninstall
    cut = (ROOT / "scripts" / "network_cut_test.sh").read_text()
    assert "--uid-owner" in cut and "trap cleanup EXIT" in cut, "must only cut the recorder's own traffic"


@pytest.mark.skipif(not Path("/usr/bin/systemd-analyze").exists(), reason="systemd-analyze not available")
def test_systemd_units_parse_cleanly():
    for f in sorted(DEPLOY.glob("composite-recorder*.service")):
        out = subprocess.run(["systemd-analyze", "verify", str(f)], capture_output=True, text=True)
        problems = [ln for ln in (out.stdout + out.stderr).splitlines()
                    if ln.strip() and "is not executable" not in ln and "venv/bin/python" not in ln]
        assert not problems, problems


def test_shipped_config_matches_built_in_defaults_and_points_at_real_hosts():
    shipped = Config.load(ROOT / "config.yaml")
    assert shipped.fingerprint() == Config({}).fingerprint(), "config.yaml and DEFAULTS drifted apart"
    c = DEFAULTS["collectors"]
    assert c["binance_orderbook"]["ws_base"] == "wss://fstream.binance.com/public"
    assert c["binance_liquidations"]["ws_base"] == "wss://fstream.binance.com/market"
    assert c["binance_orderbook"]["snapshot_interval_s"] == 10
    assert c["binance_open_interest"]["interval_s"] == 60 and c["okx_open_interest"]["interval_s"] == 60
    assert c["binance_long_short_ratio"]["interval_s"] == 300
    assert c["okx_announcements"]["interval_s"] == 60 and c["binance_announcements"]["interval_s"] == 60
    assert c["defillama_stablecoins"]["interval_s"] == 86400 and c["hyperliquid_overview"]["interval_s"] == 3600
    assert all(not c[n]["enabled"] for n in ("news_aggregator", "fred_macro", "x_grok"))


def test_requirements_are_pinned_and_few():
    reqs = [ln.strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    assert len(reqs) == 3 and all("==" in r for r in reqs)


def test_recorder_never_contains_trading_or_signed_calls():
    """Record only: no order endpoints, no request signing anywhere in the package."""
    text = "\n".join(p.read_text() for p in (ROOT / "qz_recorder").rglob("*.py"))
    for forbidden in ("/fapi/v1/order", "/api/v5/trade", "hmac", "X-MBX-APIKEY", "OK-ACCESS-SIGN", '"exchange"'):
        assert forbidden not in text, forbidden
