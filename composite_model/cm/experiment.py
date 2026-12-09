"""可重現（規格 1.7）：每個實驗一份設定檔；輸出含設定檔副本、結果表、圖、執行紀錄。"""
import hashlib
import json
import os
import platform
import shutil
from importlib import metadata
from pathlib import Path

import yaml

from cm.store import now_utc

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "hmmlearn", "matplotlib", "pyarrow", "PyYAML"]


def single_thread():
    """固定單執行緒，避免平行運算造成的微小數值差異。必須在載入數值套件之前呼叫。"""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def versions() -> dict:
    v = {p: metadata.version(p) for p in PACKAGES}
    v["python"] = platform.python_version()
    return v


class Run:
    def __init__(self, config_path, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(config_path, self.out / "設定檔副本.yaml")
        self._log = open(self.out / "執行紀錄.log", "a")
        self.log(f"開始；設定檔 {config_path}；套件版本 {versions()}")

    def log(self, msg):
        self._log.write(f"{now_utc()} {msg}\n")
        self._log.flush()

    def save_json(self, name, obj):
        (self.out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True))
        self.log(f"寫出 {name}")


def dir_fingerprint(path, exclude=("執行紀錄.log",)) -> dict:
    """輸出資料夾內每個檔案的指紋（不含執行紀錄，因為裡面有時間戳記）。"""
    out = {}
    for f in sorted(Path(path).rglob("*")):
        if f.is_file() and f.name not in exclude:
            out[str(f.relative_to(path))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out
