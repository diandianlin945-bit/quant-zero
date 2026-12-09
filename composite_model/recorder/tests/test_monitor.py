"""Hourly self-check: stale data (> 5x frequency) and disk (> 70 %) must notify."""
import json
from collections import namedtuple

from conftest import run_recorder
from qz_recorder.config import Config, Paths
from qz_recorder.monitor import evaluate, selfcheck, status_text
from qz_recorder.notifier import Notifier
from qz_recorder.storage import write_json_atomic

DU = namedtuple("DU", "total used free")
NOW = 1_796_800_000_000


def _status(age_s=None, **over):
    age_s = age_s or {}
    def keys(name, ks):
        return {k: {"last_record_ms": None if age_s.get(name) is None else NOW - int(age_s[name] * 1000),
                    "last_alive_ms": None if age_s.get(name + ":alive", age_s.get(name)) is None
                    else NOW - int(age_s.get(name + ":alive", age_s.get(name)) * 1000)} for k in ks}
    st = {"started_ms": NOW - 7 * 86_400_000, "updated_ms": NOW - 5_000, "collectors": {
        "binance_orderbook": {"data_type": "binance_orderbook", "expected_interval_s": 10, "stale_basis": "record",
                              "keys": keys("binance_orderbook", ["BTCUSDT", "ETHUSDT"])},
        "binance_open_interest": {"data_type": "binance_open_interest", "expected_interval_s": 60,
                                  "stale_basis": "record", "keys": keys("binance_open_interest", ["BTCUSDT"])},
        "defillama_stablecoins": {"data_type": "stablecoin_supply", "expected_interval_s": 86400,
                                  "stale_basis": "record", "keys": keys("defillama_stablecoins", ["all"])},
        "binance_liquidations": {"data_type": "binance_liquidations", "expected_interval_s": 60,
                                 "stale_basis": "alive", "max_quiet_s": 86400,
                                 "keys": keys("binance_liquidations", ["BTCUSDT"])},
    }}
    st.update(over)
    return st


FRESH = {"binance_orderbook": 4, "binance_open_interest": 30, "defillama_stablecoins": 3600,
         "binance_liquidations": 600, "binance_liquidations:alive": 10}


def _cfg(tmp_path):
    return Config({"data_dir": str(tmp_path)})


def test_fresh_data_raises_no_alert(tmp_path):
    r = evaluate(_cfg(tmp_path), _status(FRESH), NOW)
    assert r["problems"] == [] and r["process"] == "running"


def test_alert_only_when_older_than_five_times_the_frequency(tmp_path):
    cfg = _cfg(tmp_path)
    just_ok = evaluate(cfg, _status({**FRESH, "binance_orderbook": 49}), NOW)        # 10 s x 5 = 50 s
    assert just_ok["problems"] == []
    stale = evaluate(cfg, _status({**FRESH, "binance_orderbook": 51}), NOW)
    assert sorted(p["id"] for p in stale["problems"]) == ["binance_orderbook/BTCUSDT", "binance_orderbook/ETHUSDT"]
    oi = evaluate(cfg, _status({**FRESH, "binance_open_interest": 301}), NOW)         # 60 s x 5 = 300 s
    assert [p["id"] for p in oi["problems"]] == ["binance_open_interest/BTCUSDT"]
    daily_ok = evaluate(cfg, _status({**FRESH, "defillama_stablecoins": 4.9 * 86400}), NOW)
    assert daily_ok["problems"] == []
    daily = evaluate(cfg, _status({**FRESH, "defillama_stablecoins": 5.1 * 86400}), NOW)
    assert [p["id"] for p in daily["problems"]] == ["defillama_stablecoins/all"]


def test_source_that_never_delivered_is_reported(tmp_path):
    r = evaluate(_cfg(tmp_path), _status({**FRESH, "binance_open_interest": None}), NOW)
    assert [p["id"] for p in r["problems"]] == ["binance_open_interest/BTCUSDT"]


def test_liquidations_use_connection_liveness_not_event_time(tmp_path):
    cfg = _cfg(tmp_path)
    # no liquidation for 3 hours is normal as long as ping/pong proves the stream is up
    quiet_but_alive = evaluate(cfg, _status({**FRESH, "binance_liquidations": 3 * 3600}), NOW)
    assert quiet_but_alive["problems"] == []
    dead = evaluate(cfg, _status({**FRESH, "binance_liquidations:alive": 301}), NOW)
    assert [p["kind"] for p in dead["problems"]] == ["stale"]
    silent_25h = evaluate(cfg, _status({**FRESH, "binance_liquidations": 25 * 3600}), NOW)
    assert [p["kind"] for p in silent_25h["problems"]] == ["quiet"]


def test_dead_process_is_reported(tmp_path):
    r = evaluate(_cfg(tmp_path), _status(FRESH, updated_ms=NOW - 600_000), NOW)
    assert r["process"] == "not_updating" and r["problems"][0]["kind"] == "process"
    assert evaluate(_cfg(tmp_path), None, NOW)["process"] == "never_started"


def test_selfcheck_notifies_then_reports_recovery(tmp_path):
    cfg = _cfg(tmp_path)
    paths = Paths(tmp_path)
    paths.ensure()
    sent = []
    notifier = Notifier(paths.notifications, env={"NOTIFY_WEBHOOK_URL": "https://example.invalid/hook"},
                        sender=lambda url, body, headers: sent.append((url, json.loads(body))))
    ok_disk = lambda p: DU(100, 50, 50)  # noqa: E731

    write_json_atomic(paths.status, _status({**FRESH, "binance_orderbook": 120}))
    r1 = selfcheck(cfg, notifier, now=NOW, disk_usage_fn=ok_disk)
    assert len(r1["problems"]) == 2 and len(sent) == 1
    assert "binance_orderbook / BTCUSDT" in sent[0][1]["text"]

    write_json_atomic(paths.status, _status(FRESH))
    r2 = selfcheck(cfg, notifier, now=NOW, disk_usage_fn=ok_disk)
    assert r2["problems"] == [] and r2["recovered"] == ["binance_orderbook/BTCUSDT", "binance_orderbook/ETHUSDT"]
    assert len(sent) == 2 and "已恢復" in sent[1][1]["text"]

    r3 = selfcheck(cfg, notifier, now=NOW, disk_usage_fn=ok_disk)       # healthy -> silent
    assert r3["problems"] == [] and len(sent) == 2

    log = [json.loads(x) for x in paths.notifications.read_text().splitlines()]
    assert len(log) == 2 and log[0]["delivered"] == {"local_log": "ok", "webhook": "ok"}
    checks = (paths.logs / "selfcheck.jsonl").read_text().splitlines()
    assert len(checks) == 3, "every hourly check leaves a line of evidence"


def test_disk_above_70_percent_notifies(tmp_path):
    cfg = _cfg(tmp_path)
    paths = Paths(tmp_path)
    paths.ensure()
    write_json_atomic(paths.status, _status(FRESH))
    notifier = Notifier(paths.notifications, env={})
    assert selfcheck(cfg, notifier, now=NOW, disk_usage_fn=lambda p: DU(1000, 699, 301))["problems"] == []
    r = selfcheck(cfg, notifier, now=NOW, disk_usage_fn=lambda p: DU(1000, 701, 299))
    assert [p["kind"] for p in r["problems"]] == ["disk"]
    log = [json.loads(x) for x in paths.notifications.read_text().splitlines()]
    assert len(log) == 1 and "70" in log[0]["text"] and log[0]["level"] == "warning"


def test_notifier_always_logs_locally_and_survives_broken_channels(tmp_path):
    def broken(url, body, headers):
        raise OSError("network down")
    n = Notifier(tmp_path / "n.jsonl", env={"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1",
                                            "NOTIFY_WEBHOOK_URL": "https://example.invalid"}, sender=broken)
    assert n.channels() == ["local_log", "telegram", "webhook"]
    rec = n.send("warning", "title", "text")
    assert rec["delivered"]["local_log"] == "ok" and rec["delivered"]["telegram"].startswith("failed")
    assert json.loads((tmp_path / "n.jsonl").read_text())["title"] == "title"
    assert Notifier(tmp_path / "n2.jsonl", env={}).channels() == ["local_log"]


def test_selfcheck_on_real_status_file_flags_only_the_broken_source(tmp_path):
    """End to end against the mock: OKX is down the whole time, everything else is healthy."""
    def before(mock):
        mock.http_fail.add("/api/v5/public/open-interest")
    run = run_recorder(tmp_path, duration_s=3.0, before=before)
    notifier = Notifier(run.paths.notifications, env={})
    now = run.status["updated_ms"] + 100         # "one moment after the last status update"
    r = selfcheck(run.config, notifier, now=now, disk_usage_fn=lambda p: DU(100, 10, 90))
    assert sorted(p["id"] for p in r["problems"]) == ["okx_open_interest/BTCUSDT", "okx_open_interest/ETHUSDT"]
    text = status_text(run.config, now=now)
    assert "okx_open_interest / BTCUSDT" in text and "【過期】" in text and "binance_orderbook / BTCUSDT" in text
