"""第 4 輪報告排版：只讀 output/main/結果.json，不做新的計算。 python -m experiments.confirm_r4.report"""
import json
from pathlib import Path

HERE = Path(__file__).parent
BP = 1e4
NAME = {"T": "T 主動買賣量差 24 小時", "L": "L 全體帳戶多空比"}
TEST = {"A": "確認甲（換幣重驗）", "B": "確認乙（幣與幣之間比）"}


def b(x, d=0):
    return "—" if x is None else f"{x * BP:+.{d}f}"


def pct(x, d=0):
    return "—" if x is None else f"{x * 100:+.{d}f}%"


def tests_table(rows):
    L = ["| 檢定 | 特徵 | 結論 | 差距（基點） | 第 3 輪方向 | p 值 | 校正後 p | 2022 / 2023 / 2024（基點） | 檢定年份 |", "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        ys = " / ".join(b(x["yearly"][y]["diff"]) + ("" if x["yearly"][y]["in_test"] else "（不列入）") for y in ("2022", "2023", "2024"))
        v = f"**{x['verdict']}**" if x["verdict"] == "確認" else x["verdict"]
        L.append(f"| {TEST[x['test']]} | {NAME[x['feature']]} | {v} | {b(x['diff'])} | {'正' if x['expected_sign'] > 0 else '負'}（{'相同' if x['direction_matches_round3'] else '相反'}） | "
                 f"{x['p']:.3f} | {x['p_adjusted']:.3f} | {ys} | {'三年' if len(x['years_used']) == 3 else '、'.join(map(str, x['years_used']))} |")
    return "\n".join(L)


def coin_table(x):
    L = ["| 幣 | 差距（基點） | 方向與第 3 輪 | 單幣 p 值（未校正） | 2022 / 2023 / 2024（基點） |", "|---|---|---|---|---|"]
    for s, v in x["per_coin"].items():
        ys = " / ".join(b(v["yearly"][y]) for y in ("2022", "2023", "2024"))
        same = "—" if v["diff"] is None else ("相同" if v["diff"] * x.get("expected_sign", 1) > 0 else "相反")
        L.append(f"| {s.replace('USDT', '')} | {b(v['diff'])} | {same} | {'—' if v['p'] is None else format(v['p'], '.3f')} | {ys} |")
    return "\n".join(L)


def trade_table(tr):
    lab = {"T_long_high": "T：多最高、空最低（線索方向）", "T_short_high": "T：空最高、多最低", "L_short_high": "L：空最高、多最低（線索方向）", "L_long_high": "L：多最高、空最低（規格字面）"}
    L = ["| 做法 | 未扣成本：年化 / 夏普 | 扣成本：年化 / 夏普 / 最大回落 | 成本加倍：年化 / 夏普 | 每年換手（倍） | 每年成本 | 每年資金費率 | 扣成本夏普 2022 / 2023 / 2024 |", "|---|---|---|---|---|---|---|---|"]
    for k in ("T_long_high", "T_short_high", "L_short_high", "L_long_high"):
        t = tr[k]
        g, n, x2 = t["gross"], t["net"], t["net_cost_x2"]
        ys = " / ".join(f"{n['by_year'][y]['sharpe']:+.2f}" for y in ("2022", "2023", "2024"))
        L.append(f"| {lab[k]} | {pct(g['ann_return'])} / {g['sharpe']:+.2f} | {pct(n['ann_return'])} / {n['sharpe']:+.2f} / {pct(n['max_drawdown'])} | {pct(x2['ann_return'])} / {x2['sharpe']:+.2f} | "
                 f"{t['turnover_per_year']:.0f} | {pct(-t['cost_per_year'])} | {pct(t['funding_per_year'])} | {ys} |")
    return "\n".join(L)


def main():
    r = json.loads((HERE / "output" / "main" / "結果.json").read_text())
    m, s = r["main"], r["summary"]
    for x in m[:2]:
        pass
    lk, sh = r["leakcheck"]["truncation"], r["leakcheck"]["shuffle"]
    tr = r["trade"]
    by = {(x["test"], x["feature"]): x for x in m}
    yes = lambda x: "**對**" if x else "不對"
    conf = lambda k: by[k]["verdict"] == "確認"
    bL, bT = by[("B", "L")], by[("B", "T")]
    sp = r["spot_T"]
    md = f"""# 第 4 輪｜兩條線索的確認｜結果

**結論：四個檢定確認 {s['n_confirmed']} 個。L（全體帳戶多空比）在「換幣重驗」上確認；在「幣與幣之間比」上方向相同但差一點沒過。T（主動買賣量差 24 小時）兩個檢定都沒有確認。**
期末考未解鎖（讀取 {r['holdout_reads']} 次）；資料只讀到 2024-12-31。規則全部在跑之前寫定（見 `實作說明.md`），跑完沒有更改。

## 主要結果：四個檢定（接下來 24 小時報酬，未扣成本）

{tests_table(m)}

- 差距：確認甲 ＝ 10 個幣各自「最高組 − 最低組」的平均；確認乙 ＝ 每個時點「特徵最高的五分之一幣 − 最低的五分之一幣」的平均。1 基點 ＝ 0.01%。
- 「校正後 p」是四個檢定一起校正後的數字，低於 0.10 才算顯著。
- L 的兩個檢定只用 2023、2024（2022 年資料不足 95%，數字照列但不列入）。
- 確認乙共 {bL['points_total']} 個時點；因有值的幣不足 15 個而略過：T {bT['skipped_few_coins']} 個、L {bL['skipped_few_coins']} 個（幾乎都在 2022 年 1 月官方資料空白那 19 天）。
- 確認乙的 95% 區間：T {b(bT['ci95'][0])} ～ {b(bT['ci95'][1])} 基點；L {b(bL['ci95'][0])} ～ {b(bL['ci95'][1])} 基點。

## 逐幣結果（確認甲，參考）

### T 主動買賣量差 24 小時（第 3 輪方向：正）
{coin_table({**by[('A', 'T')], 'expected_sign': 1})}

### L 全體帳戶多空比（第 3 輪方向：負）
{coin_table({**by[('A', 'L')], 'expected_sign': -1})}

L 的逐幣差距只算 2023、2024；2022 那一欄是下半年，僅供參考。

## 參考項目（不作裁定）

### 接下來 72 小時報酬
{tests_table(r['ret72'])}

### T 的現貨版本（確認甲；用現貨的主動買入量算 T，報酬仍是永續的）
| 版本 | 24 小時差距（基點） | p 值 | 72 小時差距（基點） | p 值 |
|---|---|---|---|---|
| 永續版（＝主要檢定） | {b(by[('A', 'T')]['diff'])} | {by[('A', 'T')]['p']:.3f} | {b(r['ret72'][0]['diff'])} | {r['ret72'][0]['p']:.3f} |
| 現貨版 | {b(sp['ret24']['diff'])} | {sp['ret24']['p']:.3f} | {b(sp['ret72']['diff'])} | {sp['ret72']['p']:.3f} |

### 確認乙的可交易性粗估（每天 00:00 UTC 換倉；多方 +0.5、空方 −0.5）
{trade_table(tr)}

- 成本 ＝ 手續費 0.05% + 滑價 0.02%，依部位變動量計；資金費率照各幣實際費率。
- 共 {tr['L_short_high']['days']} 天；因名單內有值的幣不足而空手：T {tr['T_long_high']['days_skipped_few_coins']} 天、L {tr['L_short_high']['days_skipped_few_coins']} 天；因持有的幣隔天沒有價格而不計：T {tr['T_long_high']['days_dropped_missing_price']} 天、L {tr['L_short_high']['days_dropped_missing_price']} 天。
- 這是粗估：沒有算持有期間權重漂移、沒有考慮實際能成交的量。

## 防偷看檢查
- 截斷測試：T 抽 {lk['T']['n_tested']} 個（{lk['T']['n_coins']} 個幣），不一致 {lk['T']['n_mismatch']}；L 抽 {lk['L']['n_tested']} 個（{lk['L']['n_coins']} 個幣），不一致 {lk['L']['n_mismatch']}。
  其中同時驗到排名百分位的：T {lk['T']['with_percentile']} 個、L {lk['L']['with_percentile']} 個（多數幣只在動態名單裡用原始值，沒有夠長的歷史可以排名）。
- 打亂測試：{sh['n_runs']} 次中，出現至少一個「校正後顯著」的有 {sh['runs_with_any_bh_significant']} 次（事前定的異常門檻 {sh['flag_if_runs_with_any_at_least']} 次）；{sh['total_tests']} 個檢定中原始 p < 0.05 的有 {sh['total_raw_p_below_0.05']} 個。
- 同一設定檔連跑兩次，結果檔完全相同。

## 事前預測對錯
| 預測 | 事前把握 | 結果 |
|---|---|---|
| 確認甲 T：確認 | 三成 | {yes(conf(('A', 'T')))} |
| 確認甲 L：確認 | 一成五 | {yes(conf(('A', 'L')))} |
| 確認乙 T：確認 | 三成五 | {yes(conf(('B', 'T')))} |
| 確認乙 L：確認 | 兩成 | {yes(conf(('B', 'L')))}（方向相同，校正後 p = {bL['p_adjusted']:.3f}，差一點） |
| 四個檢定至少一個確認 | 五成 | {yes(s['n_confirmed'] > 0)} |
| 粗估扣成本後夏普值為正：T | 三成 | {yes(tr['T_long_high']['net']['sharpe'] > 0)}（{tr['T_long_high']['net']['sharpe']:+.2f}） |
| 粗估扣成本後夏普值為正：L | 兩成 | {yes(tr['L_short_high']['net']['sharpe'] > 0)}（線索方向 {tr['L_short_high']['net']['sharpe']:+.2f}；照規格字面「多最高、空最低」是 {tr['L_long_high']['net']['sharpe']:+.2f}） |

## 試驗次數
主要 {r['ledger']['main']} 個（已含在校正內）；參考 {r['ledger']['robust']} 個；合計 {r['ledger']['total']} 個。
"""
    (HERE / "結果.md").write_text(md)
    (HERE / "output" / "main" / "結果.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
