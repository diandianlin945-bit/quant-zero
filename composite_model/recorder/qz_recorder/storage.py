"""Raw storage (append-only), gap list and small state helpers.

Raw rule: every received message is appended as ONE line of JSON::

    {"recv_time_ms": 1765267200123, "kind": "data", "meta": {...}, "raw": "<text exactly as received>"}

* ``raw`` is the received text verbatim (a JSON string, so nothing is re-formatted).
* files are split by data type / key (symbol) / UTC date of ``recv_time_ms``.
* files are only ever opened in append mode; nothing in this module truncates,
  rewrites or deletes a raw line. After a day is over the daily job compresses
  the finished file to ``.jsonl.zst`` (content verified byte-for-byte before the
  uncompressed copy is removed).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from .timeutil import now_ms, utc_date_str

_SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."


def safe_name(name: str) -> str:
    out = "".join(c if c in _SAFE else "_" for c in str(name))
    return out.strip(".") or "_"


class RawWriter:
    """Append-only writer for raw lines.

    Flush policy: every line is flushed to the operating system immediately
    (survives a crash of the recorder); ``fsync`` (survives power loss) is done
    at most every ``fsync_interval_s`` seconds, on date rollover and on close.
    """

    def __init__(self, raw_root: Path, fsync_interval_s: float = 10.0):
        self.raw_root = Path(raw_root)
        self.fsync_interval_s = float(fsync_interval_s)
        self._files: dict[tuple[str, str], tuple[str, Any]] = {}
        self._dirty: set[tuple[str, str]] = set()
        self._last_fsync = time.monotonic()
        self.lines_written: dict[str, int] = {}
        self.bytes_written: dict[str, int] = {}

    def path_for(self, data_type: str, key: str, date: str) -> Path:
        return self.raw_root / safe_name(data_type) / safe_name(key) / f"{date}.jsonl"

    def _handle(self, data_type: str, key: str, date: str):
        k = (data_type, key)
        cur = self._files.get(k)
        if cur is not None and cur[0] == date:
            return cur[1]
        if cur is not None:
            self._close_handle(cur[1])
        path = self.path_for(data_type, key, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "ab")  # append only - never "w"
        self._files[k] = (date, fh)
        return fh

    @staticmethod
    def _close_handle(fh) -> None:
        try:
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fh.close()

    def write(
        self,
        data_type: str,
        key: str,
        recv_time_ms: int,
        raw: str | bytes,
        meta: dict[str, Any] | None = None,
        kind: str = "data",
    ) -> None:
        """Append one received message. ``recv_time_ms`` must be an int (UTC ms)."""
        if not isinstance(recv_time_ms, int):
            raise TypeError("recv_time_ms must be an integer number of milliseconds")
        meta = dict(meta or {})
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError:
                raw = base64.b64encode(raw).decode("ascii")
                meta["raw_encoding"] = "base64"
        record = {"recv_time_ms": recv_time_ms, "kind": kind, "meta": meta, "raw": raw}
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        fh = self._handle(data_type, key, utc_date_str(recv_time_ms))
        fh.write(line)
        fh.flush()
        self._dirty.add((data_type, key))
        self.lines_written[data_type] = self.lines_written.get(data_type, 0) + 1
        self.bytes_written[data_type] = self.bytes_written.get(data_type, 0) + len(line)
        if time.monotonic() - self._last_fsync >= self.fsync_interval_s:
            self.sync()

    def sync(self) -> None:
        for k in list(self._dirty):
            cur = self._files.get(k)
            if cur is not None:
                try:
                    os.fsync(cur[1].fileno())
                except OSError:
                    pass
        self._dirty.clear()
        self._last_fsync = time.monotonic()

    def close(self) -> None:
        for _, fh in self._files.values():
            try:
                self._close_handle(fh)
            except OSError:
                pass
        self._files.clear()
        self._dirty.clear()


# ---------------------------------------------------------------------------
# reading raw files (plain or zstd-compressed)
# ---------------------------------------------------------------------------

def raw_files_for(raw_root: Path, data_type: str, date: str) -> list[Path]:
    """All raw files (any key, plain or compressed, incl. ``.partN``) of a type/date."""
    base = Path(raw_root) / safe_name(data_type)
    if not base.is_dir():
        return []
    out: list[Path] = []
    for key_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        out.extend(sorted(key_dir.glob(f"{date}*.jsonl")))
        out.extend(sorted(key_dir.glob(f"{date}*.jsonl.zst")))
    return out


def read_raw_bytes(path: Path) -> bytes:
    path = Path(path)
    if path.name.endswith(".zst"):
        import pyarrow as pa  # only needed by the daily job / tools

        with pa.OSFile(str(path), "rb") as f, pa.CompressedInputStream(f, "zstd") as z:
            return z.read()
    return path.read_bytes()


def iter_raw_lines(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed raw records; a damaged last line (crash mid-write) is skipped."""
    for line in read_raw_bytes(path).split(b"\n"):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and isinstance(rec.get("recv_time_ms"), int):
            yield rec


def iter_raw_records(raw_root: Path, data_type: str, date: str) -> Iterator[dict[str, Any]]:
    for p in raw_files_for(raw_root, data_type, date):
        yield from iter_raw_lines(p)


def list_raw_dates(raw_root: Path, data_type: str | None = None) -> dict[str, set[str]]:
    """{data_type: {dates}} for everything found under raw/."""
    res: dict[str, set[str]] = {}
    root = Path(raw_root)
    if not root.is_dir():
        return res
    for tdir in sorted(p for p in root.iterdir() if p.is_dir()):
        if data_type and tdir.name != data_type:
            continue
        for f in tdir.glob("*/*.jsonl*"):
            res.setdefault(tdir.name, set()).add(f.name[:10])
    return res


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# gap list
# ---------------------------------------------------------------------------

class GapLog:
    """Append-only gap list (``logs/gaps.jsonl``).

    Two events per gap: ``open`` (written the moment a problem is detected, so a
    crash in the middle still leaves evidence) and ``close`` (complete record with
    ``start_ms`` / ``end_ms`` / ``duration_ms``).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.opened = 0
        self.closed = 0

    def _append(self, rec: dict[str, Any]) -> None:
        with open(self.path, "ab") as fh:
            fh.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            fh.flush()
            os.fsync(fh.fileno())

    def open(self, data_type: str, key: str, start_ms: int, reason: str, detected_ms: int | None = None) -> str:
        gap_id = uuid.uuid4().hex[:16]
        self._append({
            "event": "open", "gap_id": gap_id, "data_type": data_type, "key": key,
            "start_ms": int(start_ms), "detected_ms": int(detected_ms or now_ms()), "reason": reason,
        })
        self.opened += 1
        return gap_id

    def close(self, gap_id: str, data_type: str, key: str, start_ms: int, end_ms: int,
              reason: str, detected_ms: int, failures: int = 0) -> None:
        self._append({
            "event": "close", "gap_id": gap_id, "data_type": data_type, "key": key,
            "start_ms": int(start_ms), "end_ms": int(end_ms),
            "duration_ms": int(end_ms) - int(start_ms),
            "detected_ms": int(detected_ms), "reason": reason, "failed_attempts": failures,
        })
        self.closed += 1


def load_gaps(path: Path) -> list[dict[str, Any]]:
    """Merge open/close events into one record per gap (``end_ms`` None if still open)."""
    path = Path(path)
    gaps: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            gid = rec.get("gap_id")
            if not gid:
                continue
            g = gaps.setdefault(gid, {"gap_id": gid, "end_ms": None, "duration_ms": None})
            for k, v in rec.items():
                if k != "event":
                    g[k] = v
    return sorted(gaps.values(), key=lambda g: (g.get("start_ms", 0), g.get("data_type", "")))


class GapTracker:
    """Tracks the (at most one) open gap of a single data_type/key."""

    def __init__(self, gap_log: GapLog, data_type: str, key: str):
        self.gap_log = gap_log
        self.data_type = data_type
        self.key = key
        self._open: dict[str, Any] | None = None
        self.total = 0

    @property
    def is_open(self) -> bool:
        return self._open is not None

    def adopt(self, gap: dict[str, Any]) -> None:
        """Continue a gap left open by a previous run (crash / restart during an outage)."""
        if self._open is None:
            self._open = {"gap_id": gap["gap_id"], "start_ms": int(gap["start_ms"]),
                          "reason": str(gap.get("reason", "")) + " | recorder restarted while gap was open",
                          "detected_ms": int(gap.get("detected_ms") or gap["start_ms"]), "failures": 1}
            self.total += 1

    def fail(self, start_ms: int, reason: str) -> None:
        """Report a failure. Opens a gap if none is open; otherwise counts another attempt."""
        if self._open is None:
            detected = now_ms()
            gid = self.gap_log.open(self.data_type, self.key, start_ms, reason, detected)
            self._open = {"gap_id": gid, "start_ms": int(start_ms), "reason": reason,
                          "detected_ms": detected, "failures": 1}
            self.total += 1
        else:
            self._open["failures"] += 1

    def ok(self, end_ms: int) -> dict[str, Any] | None:
        """Report recovery. Closes the open gap (if any) and returns it."""
        if self._open is None:
            return None
        g = self._open
        self._open = None
        end_ms = max(int(end_ms), g["start_ms"])
        self.gap_log.close(g["gap_id"], self.data_type, self.key, g["start_ms"], end_ms,
                           g["reason"], g["detected_ms"], g["failures"])
        g["end_ms"] = end_ms
        return g


# ---------------------------------------------------------------------------
# small JSON state files (atomic replace; these are NOT data)
# ---------------------------------------------------------------------------

def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        fh.write((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        fh.flush()
