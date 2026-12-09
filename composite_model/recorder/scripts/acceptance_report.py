#!/usr/bin/env python3
"""驗收報告：缺口清單、每日摘要、實際磁碟成長、實際資源用量（驗收項目 1、4；項目 2 的判定）。

  python scripts/acceptance_report.py --config /etc/composite-recorder/config.yaml            # 最近 72 小時
  python scripts/acceptance_report.py --config ... --since-hours 24
  python scripts/acceptance_report.py --config ... --cut-start-ms 1796856381000 --cut-end-ms 1796856681000

報告同時印在畫面上並存到 <data_dir>/logs/acceptance/。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qz_recorder import acceptance  # noqa: E402
from qz_recorder.config import Config, Paths  # noqa: E402
from qz_recorder.storage import load_gaps  # noqa: E402
from qz_recorder.timeutil import now_ms  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", required=True)
    ap.add_argument("--since-hours", type=float, default=72.0)
    ap.add_argument("--cut-start-ms", type=int, help="斷網測試：斷網開始時間 (UTC 毫秒)")
    ap.add_argument("--cut-end-ms", type=int, help="斷網測試：斷網結束時間 (UTC 毫秒)")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    config = Config.load(a.config)
    paths = Paths(config.data_dir)
    if a.cut_start_ms and a.cut_end_ms:
        syms = config.symbols
        expected = {"binance_orderbook": syms, "binance_liquidations": syms, "binance_open_interest": syms,
                    "okx_open_interest": syms}
        v = acceptance.verify_network_cut(load_gaps(paths.gaps), a.cut_start_ms, a.cut_end_ms, expected)
        text, name = acceptance.render_network_cut(v), f"network_cut_{now_ms()}.md"
        code = 0 if v["passed"] else 1
    else:
        text = acceptance.render_markdown(acceptance.collect(config, a.since_hours))
        name, code = f"acceptance_report_{now_ms()}.md", 0
    print(text)
    if not a.no_save:
        try:
            out = paths.logs / "acceptance"
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(text, encoding="utf-8")
            print(f"已存檔：{out / name}")
        except OSError as e:
            print(f"（無法存檔：{e}；請改用錄製帳號執行或加 --no-save）")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
