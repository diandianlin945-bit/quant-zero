"""Daily job: build clean files, compress finished raw files, write the daily summary,
check the disk. Runs as its own short process (systemd timer), so the always-on
recorder never has to load the heavy Parquet library.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from .clean import TRANSFORMS, build_clean, clean_path
from .config import Config, Paths
from .notifier import Notifier
from .storage import (append_jsonl, iter_raw_lines, list_raw_dates, load_gaps, raw_files_for, read_raw_bytes,
                      sha256_bytes, write_json_atomic)
from .timeutil import add_days, day_bounds_ms, iso_utc, now_ms, today_utc

log = logging.getLogger("qz_recorder.maintenance")

CHUNK = 8 * 1024 * 1024


def compress_raw_file(path: Path, level: int = 10, archive_log: Path | None = None) -> Path | None:
    """Compress ``X.jsonl`` -> ``X.jsonl.zst`` WITHOUT ever overwriting anything.

    * the target is created exclusively; if a compressed file for that date
      already exists the new one becomes ``X.part2.jsonl.zst`` (``part3`` ...);
    * the compressed file is read back and compared (SHA-256) with the original
      before the uncompressed original is removed.
    """
    import pyarrow as pa

    path = Path(path)
    if not path.name.endswith(".jsonl") or not path.exists():
        return None
    original = path.read_bytes()
    if not original:
        path.unlink()
        return None
    stem = path.name[: -len(".jsonl")]          # e.g. 2026-12-09 or 2026-12-09.part2
    date = stem[:10]
    dst = path.with_name(f"{stem}.jsonl.zst")
    n = 2
    while dst.exists():
        dst = path.with_name(f"{date}.part{n}.jsonl.zst")
        n += 1
    codec = pa.Codec("zstd", compression_level=level)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    with open(tmp, "xb") as out:
        for i in range(0, len(original), CHUNK):   # independent zstd frames, standard `zstd -d` reads them
            out.write(codec.compress(original[i:i + CHUNK], asbytes=True))
        out.flush()
        os.fsync(out.fileno())
    sha = sha256_bytes(original)
    if sha256_bytes(read_raw_bytes_zst(tmp)) != sha:
        tmp.unlink()
        raise RuntimeError(f"verification failed for {path}; original left untouched")
    try:
        os.link(tmp, dst)          # atomic and refuses to replace an existing file
    except FileExistsError:
        tmp.unlink()
        raise
    except OSError:                # filesystem without hard links: exclusive create instead
        with open(dst, "xb") as out:
            out.write(tmp.read_bytes())
            out.flush()
            os.fsync(out.fileno())
    tmp.unlink()
    size = dst.stat().st_size
    path.unlink()
    if archive_log is not None:
        append_jsonl(archive_log, {
            "time_ms": now_ms(), "action": "compress", "source": str(path), "target": str(dst),
            "sha256": sha, "lines": original.count(b"\n"), "raw_bytes": len(original), "zst_bytes": size,
        })
    return dst


def read_raw_bytes_zst(path: Path) -> bytes:
    import pyarrow as pa

    with pa.OSFile(str(path), "rb") as f, pa.CompressedInputStream(f, "zstd") as z:
        return z.read()


def dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def disk_report(paths: Paths, disk_usage_fn: Callable = shutil.disk_usage) -> dict[str, Any]:
    du = disk_usage_fn(str(paths.root))
    return {
        "filesystem_total_bytes": du.total, "filesystem_used_bytes": du.used, "filesystem_free_bytes": du.free,
        "filesystem_used_percent": round(100.0 * du.used / du.total, 2) if du.total else None,
        "data_dir_bytes": dir_size(paths.root), "raw_bytes": dir_size(paths.raw),
        "clean_bytes": dir_size(paths.clean), "logs_bytes": dir_size(paths.logs),
    }


def count_raw(paths: Paths, data_type: str, date: str) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    size = 0
    for p in raw_files_for(paths.raw, data_type, date):
        size += p.stat().st_size
        for rec in iter_raw_lines(p):
            kinds[rec.get("kind", "data")] = kinds.get(rec.get("kind", "data"), 0) + 1
    return {"raw_lines": sum(kinds.values()), "raw_lines_by_kind": kinds, "raw_bytes_on_disk": size}


def build_summary(config: Config, date: str, disk_usage_fn: Callable = shutil.disk_usage) -> dict[str, Any]:
    """Daily summary: rows per data type, gaps, disk usage (spec: reliability requirements)."""
    import pyarrow.parquet as pq

    paths = Paths(config.data_dir)
    start, end = day_bounds_ms(date)
    types = sorted(set(list_raw_dates(paths.raw)) | set(TRANSFORMS))
    per_type: dict[str, Any] = {}
    gaps_all = load_gaps(paths.gaps)
    now = now_ms()
    for t in types:
        info = count_raw(paths, t, date)
        cp = clean_path(paths.clean, t, date)
        info["clean_rows"] = pq.read_metadata(cp).num_rows if cp.exists() else None
        info["clean_bytes"] = cp.stat().st_size if cp.exists() else None
        g = [x for x in gaps_all if x.get("data_type") == t
             and x.get("start_ms", 0) < end and (x.get("end_ms") or now) >= start]
        info["gap_count"] = len(g)
        info["gap_total_seconds"] = round(sum(
            (min(x.get("end_ms") or now, end) - max(x["start_ms"], start)) for x in g) / 1000, 1)
        info["gaps_still_open"] = sum(1 for x in g if x.get("end_ms") is None)
        per_type[t] = info
    disk = disk_report(paths, disk_usage_fn)
    return {
        "date": date, "generated_ms": now, "generated_utc": iso_utc(now),
        "data_types": per_type,
        "gap_count_total": sum(v["gap_count"] for v in per_type.values()),
        "disk": disk,
    }


def summary_text(s: dict[str, Any]) -> str:
    lines = [f"每日摘要 {s['date']} (UTC)", "資料類型 | 今日筆數(raw) | clean 筆數 | 缺口數 | 缺口秒數"]
    for t, v in s["data_types"].items():
        lines.append(f"{t} | {v['raw_lines']} | {v['clean_rows'] if v['clean_rows'] is not None else '-'} | "
                     f"{v['gap_count']} | {v['gap_total_seconds']}")
    d = s["disk"]
    lines.append(f"缺口總數：{s['gap_count_total']}")
    lines.append(f"磁碟：資料夾共 {d['data_dir_bytes'] / 1e6:.1f} MB（raw {d['raw_bytes'] / 1e6:.1f} MB、"
                 f"clean {d['clean_bytes'] / 1e6:.1f} MB），整顆磁碟已用 {d['filesystem_used_percent']}%")
    return "\n".join(lines)


def rebuild_clean(config: Config, date: str | None = None, data_type: str | None = None) -> list[dict[str, Any]]:
    """Rebuild clean files from raw (one date, or everything)."""
    paths = Paths(config.data_dir)
    level = int(config.section("storage").get("parquet_zstd_level", 9))
    results = []
    for t, dates in sorted(list_raw_dates(paths.raw, data_type).items()):
        for d in sorted(dates):
            if date and d != date:
                continue
            results.append(build_clean(paths.raw, paths.clean, t, d, level))
    return results


def daily_job(config: Config, notifier: Notifier | None = None, date: str | None = None,
              today: str | None = None, disk_usage_fn: Callable = shutil.disk_usage) -> dict[str, Any]:
    """Everything that happens once a day. ``date`` = day to summarise (default: yesterday UTC)."""
    paths = Paths(config.data_dir)
    paths.ensure()
    today = today or today_utc()
    date = date or add_days(today, -1)
    notifier = notifier or Notifier(paths.notifications)
    st = config.section("storage")
    actions: dict[str, Any] = {"clean": [], "compressed": [], "errors": []}

    # 1) clean + 2) compress, for every finished day that still has work to do
    for t, dates in sorted(list_raw_dates(paths.raw).items()):
        for d in sorted(dates):
            if d >= today:
                continue           # today's files are still being written
            plain = [p for p in raw_files_for(paths.raw, t, d) if p.name.endswith(".jsonl")]
            cp = clean_path(paths.clean, t, d)
            try:
                if t in TRANSFORMS and (plain or not cp.exists()):
                    actions["clean"].append(build_clean(paths.raw, paths.clean, t, d,
                                                        int(st.get("parquet_zstd_level", 9))))
                for p in plain:
                    dst = compress_raw_file(p, int(st.get("zstd_level", 10)), paths.archive_log)
                    if dst:
                        actions["compressed"].append(str(dst))
            except Exception as e:  # noqa: BLE001 - keep going with the other files
                log.exception("daily job failed for %s %s", t, d)
                actions["errors"].append(f"{t} {d}: {type(e).__name__}: {e}")

    # 3) summary
    summary = build_summary(config, date, disk_usage_fn)
    summary["actions"] = {"clean_built": len(actions["clean"]), "raw_files_compressed": len(actions["compressed"]),
                          "errors": actions["errors"]}
    write_json_atomic(paths.daily_summary / f"{date}.json", summary)
    notifier.send("info", f"錄製每日摘要 {date}", summary_text(summary))
    if actions["errors"]:
        notifier.send("warning", "每日整理工作有錯誤", "\n".join(actions["errors"][:10]))

    # 4) disk
    mon = config.section("monitor")
    pct = summary["disk"]["filesystem_used_percent"]
    if pct is not None and pct >= float(mon.get("disk_warn_percent", 70)):
        level = "critical" if pct >= float(mon.get("disk_critical_percent", 90)) else "warning"
        notifier.send(level, f"磁碟使用率 {pct}% 已超過 {mon.get('disk_warn_percent', 70)}%",
                      f"錄製資料夾目前 {summary['disk']['data_dir_bytes'] / 1e9:.2f} GB。請清出空間或擴充磁碟。")
    return summary
