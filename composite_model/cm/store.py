"""資料儲存（規格 1.2）。
raw/   原始資料原樣保存，永不覆寫。
clean/ 清理後資料（欄式壓縮檔 parquet+zstd，按資料種類與月份分檔），可由 raw 重建。
logs/  每次下載、每次讀取期末考的紀錄。"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
LOGS = DATA / "logs"


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def raw_write_once(path: Path, blob: bytes) -> str:
    """原始檔只寫一次。已存在且內容相同 → 'unchanged'；內容不同 → 另存新版本檔，舊檔不動 → 'conflict'。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(blob)
        return "new"
    if sha256(path.read_bytes()) == sha256(blob):
        return "unchanged"
    n = 2
    while path.with_name(f"{path.name}.v{n}").exists():
        n += 1
    path.with_name(f"{path.name}.v{n}").write_bytes(blob)
    return "conflict"


def log_event(name: str, record: dict):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"{name}.jsonl", "a") as f:
        f.write(json.dumps({"logged_at_utc": now_utc(), **record}, ensure_ascii=False) + "\n")


def read_log(name: str):
    p = LOGS / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_clean(kind: str, symbol: str, part: str, df: pd.DataFrame):
    p = CLEAN / kind / symbol / f"{part}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, compression="zstd", index=False)


def read_clean(kind: str, symbol: str) -> pd.DataFrame:
    files = sorted((CLEAN / kind / symbol).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"沒有清理後資料：{kind}/{symbol}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values("event_time_ms", kind="stable").reset_index(drop=True)
