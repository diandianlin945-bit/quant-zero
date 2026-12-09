#!/usr/bin/env python3
"""驗收項目 3：隨機抽 10 張掛單簿快照，與其他來源交叉核對。

  python scripts/orderbook_crosscheck.py --config /etc/composite-recorder/config.yaml                # history 模式
  python scripts/orderbook_crosscheck.py --config /etc/composite-recorder/config.yaml --mode live

history：任意過去的快照 → 對幣安 1 分鐘 K 線、OKX 1 分鐘 K 線（價格與時間是否吻合）。
live   ：錄製程式正在跑時，快照剛存下的瞬間抓幣安 REST 掛單簿比對（含檔位）。
為什麼不能直接比對「過去某一刻的完整掛單簿」：沒有任何免費來源提供歷史掛單簿。
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qz_recorder import crosscheck  # noqa: E402
from qz_recorder.config import Config, Paths  # noqa: E402
from qz_recorder.timeutil import now_ms  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", required=True)
    ap.add_argument("--mode", choices=["history", "live"], default="history")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None, help="固定亂數種子（可重現同一批抽樣）")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    config = Config.load(a.config)
    if a.mode == "history":
        result = asyncio.run(crosscheck.history_check(config, a.n, a.seed))
    else:
        result = asyncio.run(crosscheck.live_check(config, a.n))
    text = crosscheck.render(result)
    print(text)
    if not a.no_save:
        try:
            out = Paths(config.data_dir).logs / "acceptance"
            out.mkdir(parents=True, exist_ok=True)
            p = out / f"orderbook_crosscheck_{a.mode}_{now_ms()}.md"
            p.write_text(text, encoding="utf-8")
            print(f"已存檔：{p}")
        except OSError as e:
            print(f"（無法存檔：{e}）")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
