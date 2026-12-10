"""把 output/<階段>/結果.json 排成給人看的 結果.md。只排版，不計算任何新數字。
用法（在 composite_model/ 底下）：python -m experiments.state_r2.report main"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = {"m1": "1｜人工規則（F1）", "m2": "2｜隱藏狀態模型（F1）", "m3": "3｜高斯混合（F1）", "m4": "4｜隱藏狀態模型（F2）", "m5": "5｜高斯混合（F2）"}
SHORT = {"m1": "方法 1", "m2": "方法 2", "m3": "方法 3", "m4": "方法 4", "m5": "方法 5", "z0": "乙零 固定 1 倍", "z1": "乙一 簡單波動調整",
         "trend": "一直跟慢速趨勢", "bh": "買進持有"}
MS = ["m1", "m2", "m3", "m4", "m5"]


def f2(x, plus=True):
    return "—" if x is None else (f"{x:+.2f}" if plus else f"{x:.2f}")


def pct(x, d=0):
    return "—" if x is None else f"{100 * x:.{d}f}%"


def ci(c):
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def pv(p):
    return f"{p:.3f}" if p >= 0.001 else "<0.001"


def tick(b):
    return "對" if b else "不對"


def main(stage):
    out = HERE / "output" / stage
    r = json.loads((out / "結果.json").read_text())
    A, B, C = r["A"], r["B"], r["C"]
    Hm = sorted(C, key=int)
    main_H = [h for h in Hm if h == "168"][0]
    Cm = C[main_H]
    years = [x["label"] for x in r["rounds"]]
    L = []
    w = L.append
    rehearsal = stage != "main"
    w("# 狀態層第 2 輪｜結果" + ("（彩排：只用 2021 年底以前的資料，不作任何結論）" if rehearsal else ""))
    w("")
    w(f"規格：`規格_研究線裁定與狀態層第2輪_2026-12-10.md` 第三部分；解讀：`實作說明.md`（正式跑之前已存檔）。")
    w(f"測試期：{r['rounds'][0]['test'][0][:10]} ～ {r['data_end'][:10]} 前一日，逐年前推 {len(years)} 個回合。訓練起算日 {r['train_start'][:10]}。"
      f"期末考讀取次數：{r['holdout_reads']}（全程上鎖）。")
    w("")
    # ---------- 一頁結果表 ----------
    w("## 一、一頁結果表")
    w("")
    w("| 方法 | 尺甲｜對漲跌有分辨力？ | 尺甲（確認用）｜對波動有分辨力？ | 尺乙｜用狀態調部位大小 | 尺丙｜用狀態決定何時跟慢速趨勢 |")
    w("|---|---|---|---|---|")
    for m in MS:
        a, v, b, c = A[m]["ret24"], A[m]["vol24"], B["methods"][m], Cm["methods"][m]
        w(f"| {NAME[m]} | **{a['verdict']}**（p = {pv(a['p'])}；方向一致 {a['n_consistent_years']}/{len(years)} 年） "
          f"| {v['verdict']}（p = {pv(v['p'])}；{v['n_consistent_years']}/{len(years)} 年） "
          f"| **{b['verdict']}**（夏普 {f2(b['sharpe'])}；對乙一 {f2(b['vs_z1']['diff'])} {ci(b['vs_z1']['ci95'])}） "
          f"| **{c['verdict']}**（夏普 {f2(c['sharpe'])}；對一直跟 {f2(c['vs_trend']['diff'])} {ci(c['vs_trend']['ci95'])}；"
          f"{'高於' if c['beats_random_half_q95'] else '未高於'}隨機版第 95 百分位 {f2(c['random_half']['q95'])}） |")
    w("")
    pa = B["perf"]["all"]
    pc = Cm["perf"]["all"]
    w(f"對照：乙零（固定 1 倍）夏普 {f2(pa['z0']['sharpe_net'])}、乙一（簡單波動調整）夏普 {f2(pa['z1']['sharpe_net'])}；"
      f"一直跟慢速趨勢夏普 {f2(pc['trend']['sharpe_net'])}、買進持有夏普 {f2(pc['bh']['sharpe_net'])}。全部扣成本。")
    w("")
    # ---------- 預測 ----------
    w("## 二、事前預測對錯")
    w("")
    f1p = [A[m]["ret24"]["verdict"] == "通過" for m in ("m1", "m2", "m3")]
    f2p = [A[m]["ret24"]["verdict"] == "通過" for m in ("m4", "m5")]
    volp = [A[m]["vol24"]["verdict"] == "通過" for m in MS]
    z1 = B["z1_vs_z0"]
    bp = [B["methods"][m]["verdict"] == "通過" for m in MS]
    cp = [Cm["methods"][m]["verdict"] == "通過" for m in MS]
    tpy = pc["trend"]["position_changes_per_year"]
    w("| 預測 | 事前把握 | 結果 |")
    w("|---|---|---|")
    w(f"| 尺甲方向：F1 三個方法通過 | 各一成 | 通過 {sum(f1p)} 個（方法 1、2、3 依序：{'、'.join('通過' if x else '未通過' for x in f1p)}） |")
    w(f"| 尺甲方向：F2 兩個方法至少一個通過 | 兩成五 | {'有' if any(f2p) else '沒有'}（通過 {sum(f2p)} 個） |")
    w(f"| 尺甲波動：五個方法都通過 | 九成 | {'是' if all(volp) else '否'}（通過 {sum(volp)} 個） |")
    w(f"| 尺乙：乙一贏過乙零 | 五成 | {'是' if z1['diff'] > 0 else '否'}（夏普 {f2(z1['a'])} 對 {f2(z1['b'])}；差距 {f2(z1['diff'])}，區間 {ci(z1['ci95'])}） |")
    w(f"| 尺乙：乙二通過 | 一成五 | {'有' if any(bp) else '沒有'}（通過 {sum(bp)} 個） |")
    w(f"| 尺丙：至少一個方法通過 | 一成五 | {'有' if any(cp) else '沒有'}（通過 {sum(cp)} 個） |")
    w(f"| 慢速趨勢每年交易次數低於 80 | 八成 | {'是' if tpy < 80 else '否'}（每年 {tpy:.0f} 次） |")
    w("")
    # ---------- 尺甲 ----------
    w("## 三、尺甲｜資訊檢定（未扣成本，不涉及任何打法）")
    w("")
    w("檢定量 ＝ 各組「接下來 24 小時報酬」平均的最大值 − 最小值。p 值是在「狀態與報酬無關」的假設下，以週為單位抽樣 5,000 次得到的。")
    w("")
    w("| 方法 | 檢定量 | 無關時的第 95 百分位 | p 值 | 方向與訓練期一致的年數 | 結論 | 參考：72 小時報酬 p | 參考：編號照原樣合併 p | 參考：各年單獨 p |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in MS:
        a = A[m]["ret24"]
        yp = "、".join(f"{y['year']}：{pv(y['p_year_alone'])}" for y in a["yearly"])
        w(f"| {NAME[m]} | {100 * a['stat']:.2f}% | {100 * a['null_q95']:.2f}% | {pv(a['p'])} | {a['n_consistent_years']}/{len(years)} | **{a['verdict']}** "
          f"| {pv(A[m]['ret72']['p'])} | {pv(a['ref_natural_labels']['p'])} | {yp} |")
    w("")
    w("各組的平均（依訓練期報酬名次合併；名次 0 ＝ 訓練期報酬最低的狀態）：")
    w("")
    w("| 方法 | " + " | ".join(f"名次 {i}" for i in range(4)) + " |")
    w("|---|---|---|---|---|")
    for m in MS:
        a = A[m]["ret24"]
        cells = [f"{100 * a['rank_means'][str(i)]:+.2f}%（{a['rank_hours'][str(i)]:,} 小時）" if str(i) in a["rank_means"] else "—" for i in range(4)]
        w(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    w("")
    w("逐年方向檢查（訓練期報酬最高的狀態，在測試年是否仍高於訓練期最低的狀態）：")
    w("")
    w("| 方法 | " + " | ".join(years) + " |")
    w("|---|" + "---|" * len(years))
    for m in MS:
        mm = lambda x, n: f"{100 * x:+.2f}%" if n > 0 else "未出現"
        cells = [f"{'一致' if y['consistent'] else '不一致'}（高 {mm(y['test_mean_high'], y['test_hours_high'])}／低 {mm(y['test_mean_low'], y['test_hours_low'])}"
                 + ("；時數不足 24 小時" if min(y['test_hours_high'], y['test_hours_low']) < 24 else "") + "）" for y in A[m]["ret24"]["yearly"]]
        w(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    w("")
    w("確認用：同樣的檢定改成「接下來 24 小時實現波動」。")
    w("")
    w("| 方法 | 波動最低組 → 最高組的平均 | p 值 | 一致年數 | 結論 |")
    w("|---|---|---|---|---|")
    for m in MS:
        v = A[m]["vol24"]
        ks = sorted(v["rank_means"], key=int)
        w(f"| {NAME[m]} | {100 * v['rank_means'][ks[0]]:.2f}% → {100 * v['rank_means'][ks[-1]]:.2f}% | {pv(v['p'])} | {v['n_consistent_years']}/{len(years)} | {v['verdict']} |")
    w("")
    # ---------- 尺乙 ----------
    w("## 四、尺乙｜用狀態調整部位大小（底層：一直做多）")
    w("")
    objs = ["z0", "z1"] + MS
    w("| 對象 | 夏普（扣成本） | " + " | ".join(f"{y} 夏普" for y in years) + " | 未扣成本夏普 | 成本加倍夏普 | 年化報酬 | 最大回落 | 平均倍數 | 每年調整次數 | 手續費+滑價／年 | 資金費率／年 |")
    w("|---|---|" + "---|" * len(years) + "---|---|---|---|---|---|---|---|")
    for o in objs:
        p = pa[o]
        w(f"| {SHORT[o]} | **{f2(p['sharpe_net'])}** | " + " | ".join(f2(B['perf'][y][o]['sharpe_net']) for y in years)
          + f" | {f2(p['sharpe_gross'])} | {f2(p['sharpe_net_cost_x2'])} | {pct(p['ann_return_net'])} | {pct(p['max_drawdown_net'])} | {p['mean_abs_position']:.2f} "
          f"| {p['position_changes_per_year']:.0f} | {pct(p['fee_slip_per_year'], 1)} | {pct(p['funding_per_year'], 1)} |")
    w("")
    w("| 方法（乙二） | 對乙一的夏普差與 95% 區間 | 對乙零的夏普差與 95% 區間 | 結論 |")
    w("|---|---|---|---|")
    for m in MS:
        b = B["methods"][m]
        w(f"| {NAME[m]} | {f2(b['vs_z1']['diff'])} {ci(b['vs_z1']['ci95'])} | {f2(b['vs_z0']['diff'])} {ci(b['vs_z0']['ci95'])} | **{b['verdict']}** |")
    w(f"| 乙一對乙零（簡單做法本身有沒有用） | — | {f2(z1['diff'])} {ci(z1['ci95'])} | {'點估計較高' if z1['diff'] > 0 else '點估計沒有較高'} |")
    w("")
    w("分年的年化報酬與最大回落：")
    w("")
    w("| 對象 | " + " | ".join(f"{y} 報酬／回落" for y in years) + " |")
    w("|---|" + "---|" * len(years))
    for o in objs:
        w(f"| {SHORT[o]} | " + " | ".join(f"{pct(B['perf'][y][o]['total_return_net'])}／{pct(B['perf'][y][o]['max_drawdown_net'])}" for y in years) + " |")
    w("")
    w("各回合每個狀態對應的倍數（訓練期估計後凍結；狀態編號 0 ＝ 短波動最低）：")
    w("")
    w("| 方法 | " + " | ".join(years) + " |")
    w("|---|" + "---|" * len(years))
    for m in MS:
        w(f"| {NAME[m]} | " + " | ".join("、".join("—" if x is None else f"{x:.2f}" for x in p["methods"][m]["multiplier_by_state"]) for p in B["params"]) + " |")
    w("")
    # ---------- 尺丙 ----------
    w("## 五、尺丙｜慢速趨勢（過去 168 小時）的進出場")
    w("")
    objs = ["trend", "bh"] + MS
    w("| 對象 | 夏普（扣成本） | " + " | ".join(f"{y} 夏普" for y in years) + " | 未扣成本夏普 | 成本加倍夏普 | 年化報酬 | 最大回落 | 在場時間 | 每年交易次數 | 手續費+滑價／年 |")
    w("|---|---|" + "---|" * len(years) + "---|---|---|---|---|---|---|")
    for o in objs:
        p = pc[o]
        w(f"| {SHORT[o]} | **{f2(p['sharpe_net'])}** | " + " | ".join(f2(Cm['perf'][y][o]['sharpe_net']) for y in years)
          + f" | {f2(p['sharpe_gross'])} | {f2(p['sharpe_net_cost_x2'])} | {pct(p['ann_return_net'])} | {pct(p['max_drawdown_net'])} | {pct(p['time_in_market'])} "
          f"| {p['position_changes_per_year']:.0f} | {pct(p['fee_slip_per_year'], 1)} |")
    w("")
    w("| 方法（切換版） | 對一直跟的夏普差與 95% 區間 | 隨機版（一半時間空手）第 95 百分位／中位數 | 贏過多少比例的隨機版 | 參考：在場比例相同的隨機版第 95 百分位 | 參考：每天獨立丟銅板的隨機版第 95 百分位 | 結論 |")
    w("|---|---|---|---|---|---|---|")
    for m in MS:
        c = Cm["methods"][m]
        w(f"| {NAME[m]} | {f2(c['vs_trend']['diff'])} {ci(c['vs_trend']['ci95'])} | {f2(c['random_half']['q95'])}／{f2(c['random_half']['median'])} "
          f"| {pct(c['random_half']['share_below_switch'])} | {f2(c['random_matched']['q95'])} | {f2(c['random_half_iid']['q95'])} | **{c['verdict']}** |")
    w("")
    w("分年的年化報酬與最大回落：")
    w("")
    w("| 對象 | " + " | ".join(f"{y} 報酬／回落" for y in years) + " |")
    w("|---|" + "---|" * len(years))
    for o in objs:
        w(f"| {SHORT[o]} | " + " | ".join(f"{pct(Cm['perf'][y][o]['total_return_net'])}／{pct(Cm['perf'][y][o]['max_drawdown_net'])}" for y in years) + " |")
    w("")
    w("對照表（各回合訓練期決定；「跟」＝ 跟趨勢，「空」＝ 空手；括號內是該狀態在訓練期的時數）：")
    w("")
    w("| 方法 | " + " | ".join(years) + " |")
    w("|---|" + "---|" * len(years))
    for m in MS:
        rows = [t for t in Cm["tables"] if t["method"] == m]
        w(f"| {NAME[m]} | " + " | ".join("、".join(f"{'跟' if v['choice'] == '跟趨勢' else '空'}（{v['hours']:,}）" for _, v in sorted(t["states"].items(), key=lambda kv: int(kv[0]))) for t in rows) + " |")
    w("")
    w("穩健性版本（只列數字，不作主要結論）：")
    w("")
    w("| 慢速趨勢回看長度 | 一直跟 夏普 | 每年交易次數 | " + " | ".join(f"{SHORT[m]} 夏普（結論）" for m in MS) + " |")
    w("|---|---|---|" + "---|" * len(MS))
    for h in Hm:
        c = C[h]
        tag = "（主要）" if h == main_H else ""
        w(f"| {h} 小時{tag} | {f2(c['perf']['all']['trend']['sharpe_net'])} | {c['perf']['all']['trend']['position_changes_per_year']:.0f} | "
          + " | ".join(f"{f2(c['methods'][m]['sharpe'])}（{c['methods'][m]['verdict']}）" for m in MS) + " |")
    w("")
    # ---------- 狀態描述 ----------
    w("## 六、各方法各狀態的樣子")
    w("")
    w("每個回合各自訓練，所以各有一張表。統計範圍 ＝ 該回合的訓練期 + 測試年。狀態編號 0 ＝ 短波動最低（人工規則：0 弱趨勢低波動、1 弱趨勢高波動、2 強趨勢低波動、3 強趨勢高波動）。")
    w("主動買賣量差：正 ＝ 主動買多於主動賣。")
    w("")
    for m in MS:
        w(f"### {NAME[m]}")
        w("")
        w("| 測試年 | 狀態 | 佔時間（訓練+測試） | 測試年佔比 | 每小時波動 | 趨勢強度（帶方向） | 趨勢強度（絕對值） | 資金費率（每 8 小時） | 成交量熱度 | 主動買賣量差 24 小時 | 主動買賣量差 72 小時 | 平均持續 |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for d in r["describe"][m]:
            for s, v in sorted(d["states"].items(), key=lambda kv: int(kv[0])):
                w(f"| {d['year']} | {s} | {pct(v['share'])} | {pct(v['share_test_year'])} | {v['vol_hourly_pct']:.2f}% | {v['trend_strength']:+.2f} | {v['abs_trend_strength']:.2f} "
                  f"| {v['funding_pct_per_8h']:.4f}% | {v['volume_heat']:.2f} | {100 * v['tbi24']:+.2f}% | {100 * v['tbi72']:+.2f}% | {v['mean_duration_hours']:.0f} 小時 |")
        w("")
        w("測試年內狀態持續時間中位數：" + "、".join(f"{d['year']} {d['duration_median_test_year']:.0f} 小時" for d in r["describe"][m]) + "。")
        w("")
    # ---------- 防偷看 ----------
    lk = r["leakcheck"]
    w("## 七、防偷看檢查")
    w("")
    tf, ts, sh = lk["truncation_features"], lk["truncation_states"], lk["shuffle"]
    w(f"- **截斷測試**：特徵（含兩個新特徵）{tf['n_tested']} 個時點，不一致 {tf['n_mismatch']} 個；狀態 {ts['n_tested']} 個時點，不一致 {ts['n_mismatch']} 個。{'通過' if tf['pass'] and ts['pass'] else '未通過'}。")
    sa = sh["A_summary"]
    worst = max((abs(v["mean_sharpe"]), k) for k, v in sh.items() if "mean_sharpe" in v)
    n_sh = next(v["n_shuffles"] for v in sh.values() if "n_shuffles" in v)
    w(f"- **打亂測試**（價格報酬打亂後整條流程重跑 {n_sh} 次）：尺甲 {sa['n_tests']} 個 p 值中小於 0.05 的有 {sa['n_p_below_alpha']} 個（多於 {sa['flag_if_more_than']} 個才標記）；"
      f"慢速趨勢與切換版的未扣成本夏普、尺乙各規則相對固定 1 倍的夏普差，平均值離 0 最遠的是 {worst[0]:.2f}。{'通過' if all(v.get('pass', True) for v in sh.values()) else '未通過'}。")
    dl = lk["delay"]
    flagged = [k for k, v in dl.items() if not v["pass"]]
    w(f"- **延遲測試**（v1.1 規則：未延後績效為正才判定）：{len(dl)} 個對象，其中 {sum(v['checked'] for v in dl.values())} 個績效為正、需要判定；被標記 {len(flagged)} 個" + ("。" if not flagged else "：" + "、".join(flagged) + "（見下表與調查紀錄）。"))
    w("")
    w("| 對象 | 原版夏普 | 延後 1 小時夏普 | 差距與 95% 區間 | 是否判定 | 結果 |")
    w("|---|---|---|---|---|---|")
    for k, v in dl.items():
        tag, o = k.split(":")
        w(f"| 尺{tag}・{SHORT.get(o, o)} | {f2(v['sharpe_orig'])} | {f2(v['sharpe_delayed'])} | {f2(v['diff'])} {ci(v['ci95'])} | {'是' if v['checked'] else '否（績效為負，只記錄）'} "
          f"| {'—' if not v['checked'] else ('正常' if v['pass'] else ('標記：大幅崩壞' if v['flag_collapse'] else '標記：反而變好'))} |")
    w("")
    # ---------- 其他 ----------
    w("## 八、資料修補、分鐘掃描、試驗次數")
    w("")
    w(f"- 本輪用到的資料中，修補過的 K 線共 {r['repaired_bars_in_data']} 根（2024-10-28 19:00、20:00、21:00）。修補紀錄：`composite_model/reports/修補紀錄.md`；分鐘掃描：`composite_model/reports/分鐘資料掃描_BTCUSDT.json`；地基 v1.1 自我檢查：`composite_model/reports/地基_v1.1_檢查.md`。")
    if "ledger" in r:
        w(f"- 試驗次數帳本：{json.dumps(r['ledger'], ensure_ascii=False)}。主要結論只看主要版本。")
    w("- 套件版本：" + "、".join(f"{k} {v}" for k, v in r["versions"].items()) + "。")
    w("")
    (out / "結果.md").write_text("\n".join(L) + "\n")
    print(f"寫出 {out / '結果.md'}（{len(L)} 行）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
