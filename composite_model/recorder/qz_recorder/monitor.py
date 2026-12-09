"""Hourly self-check (spec): for every data type, how long since the last record?
If longer than 5x its frequency -> notify. Also checks the disk (> 70 % -> notify).

Runs as a separate tiny process from a systemd timer, so it still works - and
raises the alarm - when the recorder itself is hung or dead.
"""
from __future__ import annotations

import shutil
from typing import Any, Callable

from .config import Config, Paths
from .notifier import Notifier
from .storage import append_jsonl, read_json, write_json_atomic
from .timeutil import iso_utc, now_ms


def _fmt_age(seconds: float | None) -> str:
    if seconds is None:
        return "從未收到"
    if seconds < 120:
        return f"{seconds:.0f} 秒"
    if seconds < 7200:
        return f"{seconds / 60:.0f} 分鐘"
    return f"{seconds / 3600:.1f} 小時"


def evaluate(config: Config, status: dict[str, Any] | None, now: int) -> dict[str, Any]:
    """Pure function: status.json -> list of stale items (easy to test)."""
    mon = config.section("monitor")
    mult = float(mon.get("stale_multiplier", 5))
    grace_ms = float(mon.get("startup_grace_s", 120)) * 1000
    items: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    if not status:
        return {"process": "never_started", "items": [], "problems": [
            {"id": "process", "kind": "process", "text": "找不到狀態檔：錄製程式可能從未啟動。"}]}
    updated = status.get("updated_ms") or 0
    status_age_s = (now - updated) / 1000
    limit_s = max(120.0, 4 * float(mon.get("status_write_interval_s", 15)))
    process = "running"
    if status_age_s > limit_s:
        process = "not_updating"
        problems.append({"id": "process", "kind": "process",
                         "text": f"錄製主程式已 {_fmt_age(status_age_s)} 沒有更新狀態（可能已停止或當掉）。"})
    started = status.get("started_ms") or updated
    for name, c in sorted((status.get("collectors") or {}).items()):
        interval = float(c.get("expected_interval_s") or 60)
        threshold_s = mult * interval
        basis = "last_alive_ms" if c.get("stale_basis") == "alive" else "last_record_ms"
        for key, k in sorted((c.get("keys") or {}).items()):
            last = k.get(basis)
            age_s = (now - last) / 1000 if isinstance(last, int) else None
            stale = False
            if age_s is None:
                stale = (now - started) > threshold_s * 1000 + grace_ms
            elif age_s > threshold_s:
                stale = True
            item = {"id": f"{name}/{key}", "collector": name, "data_type": c.get("data_type"), "key": key,
                    "last_ms": last, "age_s": age_s, "threshold_s": threshold_s, "stale": stale}
            items.append(item)
            if stale:
                problems.append({"id": item["id"], "kind": "stale", "text":
                                 f"{c.get('data_type')} / {key}：距離上一筆 {_fmt_age(age_s)}"
                                 f"（門檻 {_fmt_age(threshold_s)} = 頻率的 {mult:g} 倍）"})
            quiet = c.get("max_quiet_s")
            if quiet and not stale:
                lr = k.get("last_record_ms")
                q_age = (now - (lr if isinstance(lr, int) else started)) / 1000
                if q_age > float(quiet):
                    problems.append({"id": f"{item['id']}#quiet", "kind": "quiet", "text":
                                     f"{c.get('data_type')} / {key}：連線正常但已 {_fmt_age(q_age)} 沒有任何事件，"
                                     f"請確認串流是否仍有效。"})
    return {"process": process, "status_age_s": status_age_s, "items": items, "problems": problems}


def selfcheck(config: Config, notifier: Notifier | None = None, now: int | None = None,
              disk_usage_fn: Callable = shutil.disk_usage) -> dict[str, Any]:
    paths = Paths(config.data_dir)
    paths.ensure()
    notifier = notifier or Notifier(paths.notifications)
    now = now or now_ms()
    mon = config.section("monitor")
    result = evaluate(config, read_json(paths.status), now)
    problems = list(result["problems"])

    du = disk_usage_fn(str(paths.root))
    pct = round(100.0 * du.used / du.total, 2) if du.total else 0.0
    result["disk_used_percent"] = pct
    if pct >= float(mon.get("disk_warn_percent", 70)):
        problems.append({"id": "disk", "kind": "disk",
                         "text": f"磁碟使用率 {pct}%，已超過 {mon.get('disk_warn_percent', 70)}%。"})

    prev = set((read_json(paths.alerts, {}) or {}).get("active", []))
    cur = {p["id"] for p in problems}
    recovered = sorted(prev - cur)
    if problems:
        critical = any(p["kind"] == "process" for p in problems) or pct >= float(mon.get("disk_critical_percent", 90))
        notifier.send("critical" if critical else "warning",
                      f"錄製自我檢查：{len(problems)} 個問題", "\n".join(p["text"] for p in problems))
    if recovered:
        notifier.send("info", "錄製自我檢查：已恢復正常", "\n".join(recovered))
    write_json_atomic(paths.alerts, {"active": sorted(cur), "updated_ms": now})
    result.update(time_ms=now, time_utc=iso_utc(now), problems=problems, recovered=recovered)
    append_jsonl(paths.logs / "selfcheck.jsonl", {
        "time_ms": now, "process": result["process"], "disk_used_percent": pct,
        "problem_ids": sorted(cur), "recovered": recovered,
        "ages_s": {i["id"]: (round(i["age_s"], 1) if i["age_s"] is not None else None) for i in result["items"]},
    })
    return result


def status_text(config: Config, now: int | None = None) -> str:
    """Human readable health report (Traditional Chinese) for `python -m qz_recorder status`."""
    paths = Paths(config.data_dir)
    now = now or now_ms()
    status = read_json(paths.status)
    r = evaluate(config, status, now)
    out = [f"現在時間 (UTC)：{iso_utc(now)}"]
    if r["process"] == "never_started":
        return "\n".join(out + ["狀態：找不到狀態檔，錄製程式可能從未啟動。"])
    out.append("主程式：" + ("運作中" if r["process"] == "running" else "【異常】沒有在更新狀態")
               + f"（{_fmt_age(r['status_age_s'])}前更新；本次啟動於 {iso_utc(status.get('started_ms'))}）")
    out.append("")
    out.append("資料類型 / 項目 | 上一筆在多久以前 | 警戒門檻 | 判定")
    for i in r["items"]:
        out.append(f"{i['data_type']} / {i['key']} | {_fmt_age(i['age_s'])} | {_fmt_age(i['threshold_s'])} | "
                   + ("【過期】" if i["stale"] else "正常"))
    out.append("")
    out.append("整體判定：" + ("全部正常" if not r["problems"] else f"有 {len(r['problems'])} 個問題"))
    for p in r["problems"]:
        out.append(" - " + p["text"])
    return "\n".join(out)
