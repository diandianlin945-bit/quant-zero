"""試驗次數帳本（規格 1.6）：每跑一個變體記一筆。同一個變體重跑不重複計數（以變體代號為準）。"""
import json
from pathlib import Path


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows = json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, variant: str, role: str, note: str = ""):
        """role：'main'（主要版本）或 'robust'（穩健性版本）。"""
        self.rows[variant] = {"role": role, "note": note}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rows, indent=1, ensure_ascii=False, sort_keys=True))

    def count(self) -> dict:
        main = sum(1 for r in self.rows.values() if r["role"] == "main")
        return {"main": main, "robust": len(self.rows) - main, "total": len(self.rows)}
