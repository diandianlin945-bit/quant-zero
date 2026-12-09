"""Evidence for the recording acceptance items (run on the VPS).

1. 72 h continuous run  -> gap list + daily summaries + restart count
2. 5-minute network cut -> ``verify_network_cut`` checks recovery and the gap entries
4. disk growth and resource usage (measured, not estimated)

(Item 3, the order-book cross-check, lives in ``crosscheck.py``.)
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .config import Config, Paths
from .maintenance import dir_size
from .storage import list_raw_dates, load_gaps, raw_files_for, read_json, read_raw_bytes
from .timeutil import iso_utc, now_ms, utc_date_str

SERVICE = "composite-recorder.service"


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    try:
        with open(path, "rb") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def resource_usage(status: dict | None) -> dict[str, Any]:
    """Actual memory / CPU of the recorder: systemd accounting if available, else /proc."""
    res: dict[str, Any] = {}
    try:
        out = subprocess.run(
            ["systemctl", "show", SERVICE, "-p", "MemoryCurrent", "-p", "MemoryPeak", "-p", "CPUUsageNSec",
             "-p", "NRestarts", "-p", "ActiveEnterTimestamp", "-p", "ActiveState", "-p", "MemoryMax",
             "-p", "CPUQuotaPerSecUSec"],
            capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            k, _, v = line.partition("=")
            res[f"systemd_{k}"] = v
    except (OSError, subprocess.SubprocessError):
        pass
    pid = (status or {}).get("pid")
    if pid and os.path.exists(f"/proc/{pid}/status"):
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith(("VmRSS", "VmHWM", "Threads")):
                    k, v = line.split(":", 1)
                    res[f"proc_{k}"] = v.strip()
            st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            ticks = os.sysconf("SC_CLK_TCK")
            cpu_s = (int(st[11]) + int(st[12])) / ticks
            res["proc_cpu_seconds_total"] = round(cpu_s, 2)
            up_s = max(1.0, (now_ms() - (status or {}).get("started_ms", now_ms())) / 1000)
            res["proc_cpu_percent_of_one_core_avg"] = round(100 * cpu_s / up_s, 3)
        except (OSError, ValueError, IndexError):
            pass
    return res


def collect(config: Config, since_hours: float = 72.0) -> dict[str, Any]:
    paths = Paths(config.data_dir)
    now = now_ms()
    since = now - int(since_hours * 3_600_000)
    status = read_json(paths.status)
    gaps = [g for g in load_gaps(paths.gaps) if (g.get("end_ms") or now) >= since]
    runs = [r for r in _read_jsonl(paths.runs) if r.get("time_ms", 0) >= since]
    starts = [r for r in runs if r.get("event") == "start"]
    summaries = []
    for p in sorted(paths.daily_summary.glob("*.json")):
        s = read_json(p)
        if s and s.get("generated_ms", 0) >= since - 86_400_000:
            summaries.append(s)
    # rows per data type and day (counted from the raw files themselves)
    rows: dict[str, dict[str, int]] = {}
    first_date = utc_date_str(since)
    for t, dates in sorted(list_raw_dates(paths.raw).items()):
        for d in sorted(x for x in dates if x >= first_date):
            n = sum(read_raw_bytes(p).count(b"\n") for p in raw_files_for(paths.raw, t, d))
            rows.setdefault(t, {})[d] = n
    archive = _read_jsonl(paths.archive_log)
    by_day: dict[str, dict[str, int]] = {}
    for a in archive:
        d = Path(a["source"]).name[:10]
        e = by_day.setdefault(d, {"raw_bytes": 0, "zst_bytes": 0})
        e["raw_bytes"] += a.get("raw_bytes", 0)
        e["zst_bytes"] += a.get("zst_bytes", 0)
    clean_by_day: dict[str, int] = {}
    for p in paths.clean.glob("*/*.parquet"):
        clean_by_day[p.stem] = clean_by_day.get(p.stem, 0) + p.stat().st_size
    selfchecks = [c for c in _read_jsonl(paths.logs / "selfcheck.jsonl") if c.get("time_ms", 0) >= since]
    notes = [n for n in _read_jsonl(paths.notifications) if n.get("time_ms", 0) >= since]
    return {
        "generated_ms": now, "since_ms": since, "since_hours": since_hours, "status": status,
        "gaps": gaps, "run_starts": starts, "summaries": summaries, "rows": rows,
        "archive_by_day": by_day, "clean_by_day": clean_by_day,
        "disk": {"data_dir_bytes": dir_size(paths.root), "raw_bytes": dir_size(paths.raw),
                 "clean_bytes": dir_size(paths.clean), "logs_bytes": dir_size(paths.logs)},
        "resources": resource_usage(status), "selfchecks": selfchecks, "notifications": notes,
    }


def render_markdown(r: dict[str, Any]) -> str:
    now = r["generated_ms"]
    st = r["status"] or {}
    L = [f"# 錄製驗收報告", "", f"- 產生時間 (UTC)：{iso_utc(now)}",
         f"- 統計範圍：最近 {r['since_hours']:g} 小時（自 {iso_utc(r['since_ms'])}）",
         f"- 目前這次啟動的開始時間：{iso_utc(st.get('started_ms'))}"]
    up_h = (now - st["started_ms"]) / 3_600_000 if st.get("started_ms") else 0
    L += [f"- 目前已連續運轉：{up_h:.1f} 小時", f"- 範圍內程式啟動次數：{len(r['run_starts'])}（1 = 沒有重啟過）", ""]

    L += ["## 1. 缺口清單", ""]
    if not r["gaps"]:
        L.append("（範圍內沒有任何缺口）")
    else:
        agg: dict[str, list] = {}
        for g in r["gaps"]:
            agg.setdefault(g["data_type"], []).append(g)
        L += ["| 資料類型 | 缺口數 | 總秒數 | 最長一次(秒) | 尚未結束 |", "|---|---|---|---|---|"]
        for t, gs in sorted(agg.items()):
            durs = [((g.get("end_ms") or now) - g["start_ms"]) / 1000 for g in gs]
            L.append(f"| {t} | {len(gs)} | {sum(durs):.1f} | {max(durs):.1f} | "
                     f"{sum(1 for g in gs if g.get('end_ms') is None)} |")
        L += ["", "| 資料類型 | 項目 | 開始 (UTC) | 結束 (UTC) | 秒數 | 原因 |", "|---|---|---|---|---|---|"]
        for g in r["gaps"]:
            end = g.get("end_ms")
            L.append(f"| {g['data_type']} | {g['key']} | {iso_utc(g['start_ms'])} | {iso_utc(end) if end else '進行中'} | "
                     f"{((end or now) - g['start_ms']) / 1000:.1f} | {str(g.get('reason', ''))[:90]} |")
    L += ["", "## 2. 每日摘要", ""]
    if not r["summaries"]:
        L.append("（還沒有每日摘要；每天 UTC 00:20 左右產生）")
    for s in r["summaries"]:
        L += [f"### {s['date']}", "", "| 資料類型 | raw 筆數 | clean 筆數 | 缺口數 | 缺口秒數 |", "|---|---|---|---|---|"]
        for t, v in s["data_types"].items():
            L.append(f"| {t} | {v['raw_lines']} | {v['clean_rows']} | {v['gap_count']} | {v['gap_total_seconds']} |")
        d = s["disk"]
        L += ["", f"磁碟：資料夾 {d['data_dir_bytes'] / 1e6:.1f} MB，整顆磁碟已用 {d['filesystem_used_percent']}%", ""]
    L += ["## 3. 各資料類型每日筆數（直接從 raw 檔數出來）", ""]
    dates = sorted({d for v in r["rows"].values() for d in v})
    if dates:
        L += ["| 資料類型 | " + " | ".join(dates) + " |", "|---|" + "---|" * len(dates)]
        for t, v in sorted(r["rows"].items()):
            L.append(f"| {t} | " + " | ".join(str(v.get(d, 0)) for d in dates) + " |")
    L += ["", "## 4. 實際磁碟成長", ""]
    d = r["disk"]
    L.append(f"- 目前資料夾總量：{d['data_dir_bytes'] / 1e6:.1f} MB（raw {d['raw_bytes'] / 1e6:.1f}、"
             f"clean {d['clean_bytes'] / 1e6:.1f}、logs {d['logs_bytes'] / 1e6:.1f}）")
    if r["archive_by_day"]:
        L += ["", "| 日期 | raw 壓縮前 MB | raw 壓縮後 MB | clean MB | 當日實際佔用 MB |", "|---|---|---|---|---|"]
        tot = []
        for day, v in sorted(r["archive_by_day"].items()):
            c = r["clean_by_day"].get(day, 0)
            tot.append(v["zst_bytes"] + c)
            L.append(f"| {day} | {v['raw_bytes'] / 1e6:.2f} | {v['zst_bytes'] / 1e6:.2f} | {c / 1e6:.2f} | "
                     f"{(v['zst_bytes'] + c) / 1e6:.2f} |")
        avg = sum(tot) / len(tot)
        L += ["", f"- 平均每天成長：{avg / 1e6:.2f} MB → 每年約 {avg * 365 / 1e9:.2f} GB"]
    else:
        L.append("- 尚無已壓縮的完整日，無法計算每日成長（需至少跑過一次每日整理）。")
    L += ["", "## 5. 實際資源用量", ""]
    if r["resources"]:
        for k, v in sorted(r["resources"].items()):
            L.append(f"- {k}: {v}")
    else:
        L.append("- 取不到（程式沒有在跑，或不是用 systemd 啟動）")
    L += ["", "## 6. 自我檢查與通知", "",
          f"- 範圍內自我檢查次數：{len(r['selfchecks'])}；其中發現問題的次數："
          f"{sum(1 for c in r['selfchecks'] if c.get('problem_ids'))}",
          f"- 範圍內發出的通知數：{len(r['notifications'])}"]
    for n in r["notifications"][-20:]:
        L.append(f"  - {n.get('time_utc')} [{n.get('level')}] {n.get('title')}")
    return "\n".join(L) + "\n"


def verify_network_cut(gaps: list[dict], cut_start_ms: int, cut_end_ms: int, expected: dict[str, list[str]],
                       tolerance_before_ms: int = 90_000, max_recovery_ms: int = 180_000) -> dict[str, Any]:
    """Acceptance item 2: after a deliberate network cut, does every source show ONE
    closed gap that starts around the cut and ends shortly after the network came back?

    ``expected``: {data_type: [keys]} for the sources to check.
    """
    rows, ok_all = [], True
    for data_type, keys in sorted(expected.items()):
        for key in keys:
            cand = [g for g in gaps if g.get("data_type") == data_type and g.get("key") == key
                    and g.get("start_ms", 0) <= cut_end_ms and (g.get("end_ms") or 10 ** 15) >= cut_start_ms]
            verdict, g = "FAIL: no gap logged for the cut", None
            if cand:
                g = min(cand, key=lambda x: abs(x["start_ms"] - cut_start_ms))
                if g.get("end_ms") is None:
                    verdict = "FAIL: gap never closed (no recovery)"
                elif not (cut_start_ms - tolerance_before_ms <= g["start_ms"] <= cut_start_ms + 30_000):
                    verdict = "FAIL: gap start does not match the cut"
                elif not (cut_end_ms - 1_000 <= g["end_ms"] <= cut_end_ms + max_recovery_ms):
                    verdict = "FAIL: gap end does not match the recovery"
                else:
                    verdict = "PASS"
            ok_all &= verdict == "PASS"
            rows.append({"data_type": data_type, "key": key, "verdict": verdict,
                         "gap_start_ms": g and g.get("start_ms"), "gap_end_ms": g and g.get("end_ms"),
                         "reason": g and g.get("reason")})
    return {"cut_start_ms": cut_start_ms, "cut_end_ms": cut_end_ms, "passed": ok_all, "rows": rows}


def render_network_cut(v: dict[str, Any]) -> str:
    L = ["# 斷網測試結果", "", f"- 斷網開始 (UTC)：{iso_utc(v['cut_start_ms'])}",
         f"- 斷網結束 (UTC)：{iso_utc(v['cut_end_ms'])}", f"- 整體結果：{'通過' if v['passed'] else '未通過'}", "",
         "| 資料類型 | 項目 | 缺口開始 | 缺口結束 | 判定 | 原因 |", "|---|---|---|---|---|---|"]
    for r in v["rows"]:
        L.append(f"| {r['data_type']} | {r['key']} | {iso_utc(r['gap_start_ms'])} | {iso_utc(r['gap_end_ms'])} | "
                 f"{r['verdict']} | {str(r['reason'] or '')[:70]} |")
    return "\n".join(L) + "\n"
