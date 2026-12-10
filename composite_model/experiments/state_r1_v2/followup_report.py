"""把 output/followup_2026-12-10/補報結果.json 轉成給人看的表格（補報_表格.md）。只排版，不計算。
用法（在 composite_model/ 底下）：python -m experiments.state_r1_v2.followup_report"""
import json
from pathlib import Path

from experiments.state_r1_v2.report import NAMES, RULE_LABELS, CH

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "followup_2026-12-10"
OBJ_NAMES = {"opt1": "切換｜選項 1 人工規則", "opt2": "切換｜選項 2 隱藏狀態模型", "opt3": "切換｜選項 3 高斯混合",
             "trend": "一直追趨勢", "rev": "一直逆勢", "half": "兩者各半", "bh": "買進持有"}
ORDER = ["opt1", "opt2", "opt3", "trend", "rev", "half", "bh"]
PER = {"dev": "開發期", "val": "驗證期"}


def pct(x, n=1):
    return f"{100 * x:+.{n}f}%"


def lab(m, s):
    return f"{s}（{RULE_LABELS[int(s)]}）" if m == "opt1" else str(s)


def main():
    r = json.loads((OUT / "補報結果.json").read_text())
    L = ["# 補報表格（研究線 2026-12-10 回覆後）", "",
         f"期末考維持上鎖，本規格讀取次數 {r['holdout_reads']}。以下全部只用開發期與驗證期資料。", ""]

    # ---- 一、替代尺 A ----
    L += ["## 一、替代尺 A（驗證期 2024-01-08 ～ 2024-12-31）", "",
          "**描述性，不作為通過與否的裁定。** 各狀態「接下來 24 小時」的平均報酬。「未扣成本」＝不計手續費、滑價、資金費率。", ""]
    summ = []
    for m in ("opt1", "opt2", "opt3"):
        a = r["ruler_a_validation"][m]
        L += [f"### {NAMES[m]}", "", "| 狀態 | 驗證期小時數 | 追趨勢（扣成本） | 追趨勢（未扣成本） | 逆勢（扣成本） | 逆勢（未扣成本） | 接下來 24 小時波動 |",
              "|---|---|---|---|---|---|---|"]
        for s in sorted(a["net"]["trend"]["hours"], key=int):
            L.append(f"| {lab(m, s)} | {a['net']['trend']['hours'][s]:,} | {pct(a['net']['trend']['means'][s], 2)} | {pct(a['gross']['trend']['means'][s], 2)} | "
                     f"{pct(a['net']['rev']['means'][s], 2)} | {pct(a['gross']['rev']['means'][s], 2)} | {100 * a['net']['vol']['means'][s]:.2f}% |")
        L += ["", "| 比較（狀態 j − 狀態 i） | 追趨勢差（扣成本） | 95% 區間 | 追趨勢差（未扣成本） | 95% 區間 | 逆勢差（扣成本） | 95% 區間 | 逆勢差（未扣成本） | 95% 區間 | 波動差 | 95% 區間 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        n_pairs = len(a["net"]["trend"]["pairs"])
        cnt = {}
        for i in range(n_pairs):
            cells = []
            for kind, metric in (("net", "trend"), ("gross", "trend"), ("net", "rev"), ("gross", "rev"), ("net", "vol")):
                p = a[kind][metric]["pairs"][i]
                star = " ＊" if p["significant"] else ""
                cells += [f"{pct(p['diff'], 2)}{star}", f"{pct(p['ci95'][0], 2)} ～ {pct(p['ci95'][1], 2)}"]
                cnt[(kind, metric)] = cnt.get((kind, metric), 0) + int(p["significant"])
            p = a["net"]["trend"]["pairs"][i]
            L.append(f"| {p['j']} − {p['i']} | " + " | ".join(cells) + " |")
        L += ["", f"＊＝區間不含 0。追趨勢：扣成本 {cnt[('net', 'trend')]}/{n_pairs} 組、未扣成本 {cnt[('gross', 'trend')]}/{n_pairs} 組；"
                  f"逆勢：扣成本 {cnt[('net', 'rev')]}/{n_pairs} 組、未扣成本 {cnt[('gross', 'rev')]}/{n_pairs} 組；波動：{cnt[('net', 'vol')]}/{n_pairs} 組。", ""]
        summ.append((m, n_pairs, cnt))
    L += ["### 小結", "", "| 方法 | 追趨勢或逆勢報酬有顯著差異的組數（扣成本） | 同上（未扣成本） | 波動有顯著差異的組數 |", "|---|---|---|---|"]
    for m, n, c in summ:
        L.append(f"| {NAMES[m]} | {c[('net', 'trend')] + c[('net', 'rev')]} / {2 * n} | {c[('gross', 'trend')] + c[('gross', 'rev')]} / {2 * n} | {c[('net', 'vol')]} / {n} |")
    L.append("")

    # ---- 二、狀態描述 ----
    L += ["## 二、每個狀態的樣子（開發期 + 驗證期）", ""]
    for m, d in r["state_description_dev_val"].items():
        L += [f"### {NAMES[m]}", "", "| 狀態 | 佔時間比例 | 平均短波動（每小時） | 平均趨勢強度（絕對值） | 趨勢方向平均 | 資金費率水位（每 8 小時） | 成交量熱度 | 平均持續 |",
              "|---|---|---|---|---|---|---|---|"]
        for s, x in sorted(d.items(), key=lambda kv: int(kv[0])):
            L.append(f"| {lab(m, s)} | {100 * x['share']:.0f}% | {x['vol_hourly_pct']:.2f}% | {x['abs_trend_strength']:.2f} | {x['trend_strength']:+.2f} | "
                     f"{x['funding_pct_per_8h']:+.4f}% | {x['volume_heat']:.2f} | {x['mean_duration_hours']:.0f} 小時 |")
        du = r["duration"]
        L += ["", f"持續時間中位數：開發期 {du['dev'][m]['median']:.0f} 小時、驗證期 {du['val'][m]['median']:.0f} 小時。", ""]

    # ---- 三、成績 ----
    L += ["## 三、七個對象的完整成績", "",
          "年化報酬＝每小時平均報酬 × 8,760（不複利）。「交易次數」＝部位改變的次數（多翻空算一次改變、兩筆成交）。"
          "「手續費＋滑價」與「資金費率」＝每年佔本金的比例（資金費率正數＝付出）。", ""]
    for p in ("dev", "val"):
        w = r["performance_window"][p]
        L += [f"### {PER[p]}（{w[0][:10]} ～ {w[1][:10]}，{w[2]:,} 小時）", "",
              "| 對象 | 夏普值（扣成本） | 夏普值（未扣成本） | 夏普值（成本加倍） | 年化報酬（扣成本） | 年化報酬（未扣成本） | 最大回落（扣成本） | 最大回落（未扣成本） | 交易次數 | 每年交易次數 | 手續費＋滑價（每年） | 資金費率（每年） | 成本吃掉未扣成本報酬的比例 | 在場時間 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for o in ORDER:
            x = r["performance"][p][o]
            tot_cost = x["fee_slip_per_year"] + x["funding_per_year"]
            share = f"{100 * tot_cost / x['ann_return_gross']:.0f}%" if x["ann_return_gross"] > 0 else "未扣成本就是負的"
            L.append(f"| {OBJ_NAMES[o]} | {x['sharpe_net']:+.2f} | {x['sharpe_gross']:+.2f} | {x['sharpe_net_cost_x2']:+.2f} | {pct(x['ann_return_net'])} | {pct(x['ann_return_gross'])} | "
                     f"{pct(x['max_drawdown_net'])} | {pct(x['max_drawdown_gross'])} | {x['n_position_changes']:,} | {x['position_changes_per_year']:.0f} | "
                     f"{100 * abs(x['fee_slip_per_year']):.1f}% | {pct(x['funding_per_year'])} | {share} | {100 * x['time_in_market']:.0f}% |")
        L += ["", "切換打法與「最佳對手」的夏普值差（描述性；區間為週區塊抽樣 95%）：", "", "| 方法 | 扣成本：最佳對手 | 差 | 95% 區間 | 未扣成本：最佳對手 | 差 | 95% 區間 |", "|---|---|---|---|---|---|---|"]
        for m in ("opt1", "opt2", "opt3"):
            a, b = r["switch_vs_best_opponent"][p]["net"][m], r["switch_vs_best_opponent"][p]["gross"][m]
            L.append(f"| {NAMES[m]} | {CH[a['best_opponent']]} | {a['diff']:+.2f} | {a['ci95'][0]:+.2f} ～ {a['ci95'][1]:+.2f} | "
                     f"{CH[b['best_opponent']]} | {b['diff']:+.2f} | {b['ci95'][0]:+.2f} ～ {b['ci95'][1]:+.2f} |")
        L.append("")

    # ---- 四、對照表 ----
    L += ["## 四、對照表（開發期決定，之後原封不動）", "", "平均報酬＝該狀態下「下一小時」扣成本報酬的平均，單位：萬分之一。", ""]
    for m, d in r["tables"].items():
        L += [f"### {NAMES[m]}", "", "| 狀態 | 開發期樣本時數 | 追趨勢平均 | 逆勢平均 | 指定打法 | 理由 |", "|---|---|---|---|---|---|"]
        for s, x in sorted(d.items(), key=lambda kv: int(kv[0])):
            L.append(f"| {lab(m, s)} | {x['hours']:,} | {1e4 * x['mean_trend']:+.2f} | {1e4 * x['mean_rev']:+.2f} | {CH[x['choice']]} | {x['why']} |")
        L.append("")

    # ---- 五、敏感度 ----
    s = r["sensitivity_zero_volume_bar_missing"]
    L += ["## 五、敏感度：2024-10-28 20:00 那根 K 線視為缺資料", "", "**事後分析，只報數字，不採用。** 凍結的模型與對照表不變（重算後對照表與原本相同："
          + "、".join(f"{NAMES[m][:4]} {'是' if v else '否'}" for m, v in s["tables_unchanged"].items()) + "）。", "",
          "| 方法 | 照原樣：切換夏普值 | 照原樣：最佳對手 | 視為缺資料：切換夏普值 | 視為缺資料：最佳對手 | 門檻結果有沒有變 | 驗證期變成「不可用」的小時數 |", "|---|---|---|---|---|---|---|"]
    for m in ("opt1", "opt2", "opt3"):
        a, b = r["gate_as_is"][m]["1"], s["gate"][m]["1"]
        ba, bb = a["best_opponent_val"], b["best_opponent_val"]
        L.append(f"| {NAMES[m]} | {a['sharpe_val']['switch']:+.2f} | {CH[ba]} {a['sharpe_val'][ba]:+.2f} | {b['sharpe_val']['switch']:+.2f} | {CH[bb]} {b['sharpe_val'][bb]:+.2f} | "
                 f"{'沒變（都不過）' if a['pass'] == b['pass'] else '變了'} | {s['hours_unavailable_in_val'][m]['missing']:,} |")
    L += ["", "成本加倍後：" + "；".join(f"{NAMES[m][:4]} {s['gate'][m]['2']['sharpe_val']['switch']:+.2f}（{'過' if s['gate'][m]['2']['pass'] else '不過'}）" for m in ("opt1", "opt2", "opt3")) + "。",
          "", f"選項 2、3 的「不可用」時段：{s['unavailable_window'][0][:16]} 到 {s['unavailable_window'][1][:16]}（驗證期結束）。", ""]
    (OUT / "補報_表格.md").write_text("\n".join(L))
    print("寫出", OUT / "補報_表格.md")


if __name__ == "__main__":
    main()
