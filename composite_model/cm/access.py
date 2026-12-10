"""資料讀取的唯一入口：期末考上鎖（規格 1.6）＋只給「可得時間 ≤ t」的資料（規格 1.1）。

- 預設上鎖：事件時間 >= 期末考起點的資料一律不回傳。
- 解鎖必須下明確指令（confirm 字串），每次解鎖寫入 data/logs/holdout_access.jsonl 並計次。
- 每份規格（spec_id）只能解鎖一次；第二次直接拒絕。"""
import sys

import pandas as pd

from cm.store import read_clean, read_log, log_event
from cm.timeutil import fmt


class HoldoutLocked(Exception):
    pass


class DataAccess:
    def __init__(self, spec_id: str, holdout_start_ms: int, data_end_ms: int | None = None, max_reads: int = 1,
                 repairs: bool = True):
        self.spec_id = spec_id
        self.holdout_start_ms = int(holdout_start_ms)
        self.data_end_ms = data_end_ms          # 整份實驗可以碰到的資料終點（事件時間 < 此值）
        self.max_reads = max_reads
        self.repairs = repairs                  # 地基 v1.1：預設套用修補層（cm.repair）；False = 存檔原樣（v1.0）
        self._unlocked = False

    # ---- 上鎖 ----
    def reads_so_far(self) -> int:
        return sum(1 for r in read_log("holdout_access") if r.get("spec_id") == self.spec_id and r.get("granted"))

    def unlock_holdout(self, confirm: str):
        want = f"UNLOCK-HOLDOUT {self.spec_id}"
        n = self.reads_so_far()
        if confirm != want:
            log_event("holdout_access", {"spec_id": self.spec_id, "granted": False, "reason": "指令不符"})
            raise HoldoutLocked(f"解鎖指令不符。需要明確指令：{want!r}")
        if n >= self.max_reads:
            log_event("holdout_access", {"spec_id": self.spec_id, "granted": False,
                                         "reason": f"已讀過 {n} 次，超過上限 {self.max_reads}"})
            raise HoldoutLocked(f"規格 {self.spec_id} 的期末考已讀過 {n} 次，不得再讀。")
        log_event("holdout_access", {"spec_id": self.spec_id, "granted": True, "read_no": n + 1,
                                     "holdout_start": fmt(self.holdout_start_ms), "argv": sys.argv})
        self._unlocked = True
        return n + 1

    @property
    def unlocked(self) -> bool:
        return self._unlocked

    def _cap(self):
        caps = [c for c in (self.data_end_ms, None if self._unlocked else self.holdout_start_ms) if c is not None]
        return min(caps) if caps else None

    # ---- 讀取 ----
    def _read(self, kind, symbol, asof_ms=None) -> pd.DataFrame:
        df = read_clean(kind, symbol)
        if kind == "klines_1h" and self.repairs:
            from cm.repair import apply
            df = apply(df, symbol)
        cap = self._cap()
        if cap is not None:
            df = df[df["event_time_ms"] < cap]
        if asof_ms is not None:
            df = df[df["available_time_ms"] <= int(asof_ms)]
        return df.reset_index(drop=True)

    def klines(self, symbol="BTCUSDT", asof_ms=None):
        return self._read("klines_1h", symbol, asof_ms)

    def funding(self, symbol="BTCUSDT", asof_ms=None):
        return self._read("funding", symbol, asof_ms)

    def table(self, kind, symbol, asof_ms=None):
        """其他種類的清理後資料（第 3 輪起）：同樣受期末考上鎖與資料終點限制。"""
        return self._read(kind, symbol, asof_ms)


def as_of(df: pd.DataFrame, t_ms: int) -> pd.DataFrame:
    """只留下在時點 t 已經可得的資料。"""
    return df[df["available_time_ms"] <= int(t_ms)].reset_index(drop=True)
