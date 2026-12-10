"""地基 v1.1 自我檢查（研究線 2026-12-10 勘誤）。用法：python -m acceptance.check_v11 → reports/地基_v1.1_檢查.md"""
import json

import numpy as np
import pandas as pd

from cm import rolling
from cm.access import DataAccess
from cm.leakcheck import delay_test
from cm.minute_scan import PRICE_GUARD_MS
from cm.store import ROOT, read_clean
from cm.timeutil import HOUR_MS, to_ms


def main():
    rows = []
    # 2.1 延遲測試
    idx = np.arange(0, 5000) * HOUR_MS
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.005, len(idx))
    lose = delay_test(pd.Series(noise - 0.0005, idx), pd.Series(noise - 0.0001, idx), seed=1)      # 本來就賠，延後少賠
    win = delay_test(pd.Series(noise + 0.0010, idx), pd.Series(noise + 0.0014, idx), seed=1)       # 本來賺，延後反而更好
    rows.append(("2.1 延遲測試：未延後為負 → 只記錄、不判定", (not lose["checked"]) and lose["pass"], f"夏普 {lose['sharpe_orig']:+.1f} → {lose['sharpe_delayed']:+.1f}，判定={lose['checked']}"))
    rows.append(("2.1 延遲測試：未延後為正、延後反而變好 → 抓到", win["checked"] and not win["pass"], f"夏普 {win['sharpe_orig']:+.1f} → {win['sharpe_delayed']:+.1f}，標記={win['flag_better']}"))
    # 2.2 修補
    cap = to_ms("2025-01-08")
    k1, k0 = DataAccess("v11-check", cap).klines(), DataAccess("v11-check", cap, repairs=False).klines()
    raw = read_clean("klines_1h", "BTCUSDT")
    raw = raw[raw["event_time_ms"] < cap].reset_index(drop=True)
    z = to_ms("2024-10-28 20:00")
    b1, b0 = k1[k1["open_time_ms"] == z].iloc[0], k0[k0["open_time_ms"] == z].iloc[0]
    rows.append(("2.2 原始與清理後資料沒有更動（不套修補的讀取 = 存檔原樣）", bool(k0.equals(raw)), f"{len(k0):,} 根逐欄相同"))
    rows.append(("2.2 修補在讀取時套上，並帶標記", bool(b0["volume"] == 0 and b1["volume"] > 0 and b1["repaired"]), f"2024-10-28 20:00 成交量 {b0['volume']:.0f} → {b1['volume']:,.0f}；上鎖範圍內 repaired 共 {int(k1['repaired'].sum())} 根"))
    changed = int((k1.drop(columns="repaired").values != k0.values).any(axis=1).sum())
    rows.append(("2.2 只有標記為修補的 K 線被改動", changed == int(k1["repaired"].sum()), f"有差異的 {changed} 根 = 標記的 {int(k1['repaired'].sum())} 根"))
    rows.append(("2.2 修補後成交量為 0 的 K 線", True, f"{int((k1['volume'] == 0).sum())} 根"))
    # 2.3 滾動視窗
    s = pd.Series(np.arange(2000, dtype=float))
    s2 = s.copy(); s2.iloc[1000] = np.nan
    ok720 = bool(np.isfinite(rolling.rmean(s2, 720).iloc[1100]))           # 720 裡缺 1 筆 = 99.86% → 可算
    ok24 = bool(np.isnan(rolling.rmean(s2, 24).iloc[1010]))                # 24 裡缺 1 筆 = 95.8% → 不可用
    s3 = s.copy(); s3.iloc[1000:1008] = np.nan
    bad720 = bool(np.isnan(rolling.rmean(s3, 720).iloc[1100]))             # 720 裡缺 8 筆 = 98.9% → 不可用
    rows.append(("2.3 視窗可用 ≥ 99% 才計算", ok720 and ok24 and bad720, f"門檻：24 小時需 {rolling.min_obs(24)} 筆、72 需 {rolling.min_obs(72)}、168 需 {rolling.min_obs(168)}、720 需 {rolling.min_obs(720)}"))
    # 2.4 掃描輸出的期末考保護
    sc = json.loads((ROOT / "reports" / "分鐘資料掃描_BTCUSDT.json").read_text())
    price_keys = {"frozen_price", "price_before", "price_after", "tape_low", "tape_high", "max_price_diff_pct", "volume_diff_pct"}
    late = [r for r in sc["zero_trade_runs"] if r["start_ms"] >= PRICE_GUARD_MS] + [x for x in sc["hourly_vs_minute_inconsistent"] if x["hour_ms"] >= PRICE_GUARD_MS]
    rp = json.loads((ROOT / "data" / "repairs" / "klines_1h" / "BTCUSDT" / "修補紀錄.json").read_text())
    late_bars = [b for d in rp["days_checked"] if to_ms(d["day"]) >= PRICE_GUARD_MS for b in d["bars"]]
    rows.append(("2.4 期末考期間的掃描與修補紀錄不含任何價格", not any(price_keys & set(r) for r in late) and not any("archive" in b for b in late_bars),
                 f"2025 年起：{len(late)} 個區段／小時、{len(late_bars)} 根 K 線，只有時間與分類"))
    L = ["# 地基 v1.1 自我檢查", "", "| 項目 | 結果 | 說明 |", "|---|---|---|"] + [f"| {a} | {'✔' if b else '✘'} | {c} |" for a, b, c in rows]
    L += ["", "**全部通過。**" if all(r[1] for r in rows) else "**有項目未通過。**"]
    (ROOT / "reports" / "地基_v1.1_檢查.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
