"""期末考結果排版：只讀 output/final/結果.json，不做新的計算、不讀資料。 python -m experiments.holdout_r1.report"""
import json
from pathlib import Path

HERE = Path(__file__).parent
ON = {"BTC": "BTC", "P10": "10 幣組合"}


def s(x):
    return "—" if x is None else f"{x:+.2f}"


def pc(x):
    return "—" if x is None else f"{x * 100:+.0f}%"


def bp(x):
    return "—" if x is None else f"{x * 1e4:+.0f}"


def main():
    r = json.loads((HERE / "output" / "final" / "結果.json").read_text())
    v, i1, i72, ru = r["verdict"], r["item1_ret24"], r["ref_ret72"], r["rule"]
    pn = {"H": "整段", "p1": r["part_names"]["p1"], "p2": r["part_names"]["p2"]}
    pf, df, ac, rf = ru["perf"], ru["diff"], ru["activity"], ru["random_flat"]
    b = i1["btc"]
    yn = lambda x: "成立" if x else "**不成立**"
    T = ["| 對象 | 期間 | R1 夏普 | 一直持有夏普 | 差 | 差的 95% 區間 | 成本加倍：R1 | 成本加倍：一直持有 |", "|---|---|---|---|---|---|---|---|"]
    for o in ON:
        for p in pn:
            d = df[o][p]["cost_x1"]
            T.append(f"| {ON[o]} | {pn[p]} | {s(pf['R1'][o][p]['sharpe'])} | {s(pf['HOLD'][o][p]['sharpe'])} | {s(d['diff'])} | {s(d['ci95'][0])} ～ {s(d['ci95'][1])} | "
                     f"{s(pf['R1'][o][p]['sharpe_cost_x2'])} | {s(pf['HOLD'][o][p]['sharpe_cost_x2'])} |")
    A = ["| 對象 | | 年化報酬 | 整段累計 | 最大回落 | 在場時間 | 交易次數（每年） |", "|---|---|---|---|---|---|---|"]
    for o in ON:
        a = ac["H"][o]
        A.append(f"| {ON[o]} | R1 | {pc(pf['R1'][o]['H']['ann_return'])} | {pc(pf['R1'][o]['H']['total_return'])} | {pc(pf['R1'][o]['H']['max_drawdown'])} | {a['time_in_market'] * 100:.0f}% | {a['trades']:.0f}（{a['trades_per_year']:.0f}） |")
        A.append(f"| {ON[o]} | 一直持有 | {pc(pf['HOLD'][o]['H']['ann_return'])} | {pc(pf['HOLD'][o]['H']['total_return'])} | {pc(pf['HOLD'][o]['H']['max_drawdown'])} | 100% | 0 |")
    G = ["| | 最低組（散戶最不偏多） | 第 2 組 | 第 3 組 | 第 4 組 | 最高組（散戶最偏多） |", "|---|---|---|---|---|---|",
         "| 接下來 24 小時平均報酬（基點） | " + " | ".join(bp(x) for x in b["means"]) + " |", "| 小時數 | " + " | ".join(str(x) for x in b["hours"]) + " |"]
    pcoin = i1["ten_coins"]["per_coin"]
    neg = sum(1 for x in pcoin.values() if x is not None and x < 0)
    nco = sum(1 for x in pcoin.values() if x is not None)
    C = ["| 幣 | 24 小時差距（基點） | 72 小時差距（基點） |", "|---|---|---|"] + [f"| {k.replace('USDT', '')} | {bp(x) if x is not None else '已下市，無資料'} | {bp(i72['ten_coins']['per_coin'][k]) if x is not None else '—'} |" for k, x in pcoin.items()]
    Y = ["| 期間 | BTC 項目一差距（基點） | 10 個幣平均差距（基點） | BTC：R1 − 一直持有（夏普差） | 10 幣組合：R1 − 一直持有 |", "|---|---|---|---|---|"]
    for p in ("p1", "p2"):
        Y.append(f"| {pn[p]} | {bp(i1['parts'][p]['btc_diff'])} | {bp(i1['parts'][p]['ten_coin_avg_diff'])} | {s(df['BTC'][p]['cost_x1']['diff'])} | {s(df['P10'][p]['cost_x1']['diff'])} |")
    mdd_ok = pf["R1"]["BTC"]["H"]["max_drawdown"] > pf["HOLD"]["BTC"]["H"]["max_drawdown"]
    hit = lambda x: "對" if x else "不對"
    md = f"""# 期末考｜驗證凍結規則 R1｜結果

**裁定：{v['verdict']}。** 期末考期間 {r['period'][0]} 至 {r['period'][1]}，只讀了一次（本規格讀取次數 {r['holdout_reads']}），讀完已重新上鎖。
規則、參數、通過條件全部在讀取前凍結並存檔；讀取後沒有更動任何東西。

## 項目一｜資訊檢定：{yn(v['item1'])}

BTC 上，散戶最偏多的那一組比最不偏多的那一組，接下來 24 小時平均報酬差 **{bp(b['diff'])} 基點**（方向為負，與線索相同），但單尾 p = **{b['p_one_sided']:.3f}**，沒有達到 0.05。

{chr(10).join(G)}

## 項目二｜凍結規則 R1 對一直持有（BTC）：{yn(v['item2'])}

- 扣成本後夏普值：R1 **{s(pf['R1']['BTC']['H']['sharpe'])}**，一直持有 **{s(pf['HOLD']['BTC']['H']['sharpe'])}** → {'R1 較高' if v['item2_cost_x1'] else 'R1 沒有較高'}。
- 成本加倍：R1 {s(pf['R1']['BTC']['H']['sharpe_cost_x2'])}，一直持有 {s(pf['HOLD']['BTC']['H']['sharpe_cost_x2'])} → {'R1 較高' if v['item2_cost_x2'] else 'R1 沒有較高'}。
- 這段期間 BTC 一直持有是賠錢的；R1 少賠了一些錢、回落較淺，但每單位風險的報酬沒有比較好。

## 研究線事前預測的對錯

| 預測 | 事前把握 | 結果 |
|---|---|---|
| 項目一成立 | 四成 | {hit(v['item1'])} |
| 項目二成立 | 五成 | {hit(v['item2'])} |
| 裁定為通過 / 部分通過 / 未通過 | 三成 / 三成五 / 三成五 | {v['verdict']} |
| R1 的最大回落小於一直持有 | 六成五 | {hit(mdd_ok)}（{pc(pf['R1']['BTC']['H']['max_drawdown'])} 對 {pc(pf['HOLD']['BTC']['H']['max_drawdown'])}） |

## 參考項目（只報數字，不影響裁定）

### 1. 項目一在固定名單 10 個幣上
平均差距 {bp(i1['ten_coins']['diff'])} 基點（單尾 p = {i1['ten_coins']['p_one_sided']:.3f}）；有資料的 {nco} 個幣中 {neg} 個為負。MATIC 已於 2024-09 下市，沒有資料。

{chr(10).join(C)}

### 2、4. R1 對一直持有（扣成本後夏普值；含分年）
{chr(10).join(T)}

### 3. 報酬、回落、在場時間、交易次數（整段，扣成本）
{chr(10).join(A)}

10 幣組合的在場時間與交易次數是 {ac['H']['P10']['n_coins']} 個還在交易的幣的平均；MATIC 那一份（1/10）全程空手，對手的那一份同樣算 0。

### 4. 分年
{chr(10).join(Y)}

### 5. R1 相對「隨機挑時間空手」
- BTC：R1 贏過 {rf['BTC']['share_below_actual'] * 100:.1f}% 的隨機版本（R1 {s(rf['BTC']['actual'])}；隨機版本中位數 {s(rf['BTC']['median'])}）。
- 10 幣組合：贏過 {rf['P10']['share_below_actual'] * 100:.1f}%（R1 {s(rf['P10']['actual'])}；中位數 {s(rf['P10']['median'])}）。

### 6. 接下來 72 小時報酬版本的項目一
- BTC：差距 {bp(i72['btc']['diff'])} 基點，單尾 p = {i72['btc']['p_one_sided']:.3f}。
- 10 個幣平均：{bp(i72['ten_coins']['diff'])} 基點，單尾 p = {i72['ten_coins']['p_one_sided']:.3f}。

## 計算過的項目清單
{chr(10).join('- ' + x for x in r['items_computed'])}

沒有計算其他任何規則、特徵或模型在這段期間的表現。
"""
    (HERE / "結果.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
