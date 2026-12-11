"""第 5 輪報告排版：只讀 output/main/結果.json，不做新的計算。 python -m experiments.rule_r5.report"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PN = {"A": "甲 2021-02～12", "y2022": "2022-07～12（不列入）", "B": "乙 2023", "C": "丙 2024", "BC": "乙＋丙"}
ON = {"BTC": "BTC", "P10": "10 幣組合"}
RN = {"R1": "R1 避開", "R2": "R2 兩端", "R3": "R3 連續"}
PS = ["A", "y2022", "B", "C", "BC"]


def s(x):
    return "—" if x is None else f"{x:+.2f}"


def pc(x):
    return "—" if x is None else f"{x * 100:+.0f}%"


def main():
    r = json.loads((HERE / "output" / "main" / "結果.json").read_text())
    m = r["main"]
    H = m["hold"]
    miss = lambda ob, p: H[ob][p]["hours_in_market"] == 0
    L = []
    L.append("| 規則 | 對象 | " + " | ".join(PN[p] for p in PS) + " | 乙＋丙 成本加倍 |")
    L.append("|---|---|" + "---|" * (len(PS) + 1))
    for ob in ON:
        L.append(f"| 對手：一直持有 | {ON[ob]} | " + " | ".join("沒有資料" if miss(ob, p) else s(H[ob][p]["sharpe"]) for p in PS) + f" | {s(H[ob]['BC']['sharpe_cost_x2'])} |")
    for R in RN:
        d = m["rules"][R]
        for ob in ON:
            cells = []
            for p in PS:
                if miss(ob, p):
                    cells.append("沒有資料")
                    continue
                v = s(d["perf"][ob][p]["sharpe"])
                if p in ("A", "B", "C"):
                    v += " ✓" if d["screen"]["cells"][f"{ob}|{p}"] else " ✗"
                cells.append(v)
            L.append(f"| {RN[R]} | {ON[ob]} | " + " | ".join(cells) + f" | {s(d['perf'][ob]['BC']['sharpe_cost_x2'])} {'✓' if d['screen']['c2_detail'][ob] else '✗'} |")
    perf = "\n".join(L)
    S = ["| 規則 | ① 六格（最多一格不符） | ② 成本加倍 | ③ 贏過隨機空手第 90 百分位 | ④ 每年交易 < 60 次 | 結論 |", "|---|---|---|---|---|---|"]
    for R in RN:
        sc, d = m["rules"][R]["screen"], m["rules"][R]
        c3 = "不適用" if R != "R1" else ("符合" if sc["c3"] else "不符") + "（" + "、".join(f"{ON[o]} {s(d['perf'][o]['BC']['sharpe'])} 對 {s(d['random_flat'][o]['p90'])}" for o in ON) + "）"
        tr = "、".join(f"{ON[o]} {d['activity'][o]['trades_per_year']:.0f}" for o in ON)
        S.append(f"| {RN[R]} | {'符合' if sc['c1'] else '不符'}（有資料的 5 格中 {sc['cells_failed_available_only']} 格不符；缺 1 格算不符） | {'符合' if sc['c2'] else '不符'} | {c3} | "
                 f"{'符合' if sc['c4'] else '不符'}（{tr}） | {'**入選**' if sc['selected'] else '淘汰'} |")
    screen = "\n".join(S)
    A = ["| 規則 | 對象 | 年化報酬（乙＋丙，扣成本） | 最大回落（乙＋丙） | 未扣成本夏普（乙＋丙） | 在場時間 | 每年交易次數 | 平均持有天數 |", "|---|---|---|---|---|---|---|---|"]
    for ob in ON:
        A.append(f"| 一直持有 | {ON[ob]} | {pc(H[ob]['BC']['ann_return'])} | {pc(H[ob]['BC']['max_drawdown'])} | {s(H[ob]['BC']['sharpe_gross'])} | 100% | — | — |")
    for R in RN:
        d = m["rules"][R]
        for ob in ON:
            a, p = d["activity"][ob], d["perf"][ob]["BC"]
            A.append(f"| {RN[R]} | {ON[ob]} | {pc(p['ann_return'])} | {pc(p['max_drawdown'])} | {s(p['sharpe_gross'])} | {a['time_in_market'] * 100:.0f}% | {a['trades_per_year']:.0f} | {a['avg_hold_days']:.1f} |")
    act = "\n".join(A)
    V = ["| 版本 | 規則 | BTC 甲 / 乙 / 丙 | BTC 乙＋丙（成本加倍） | 10 幣 乙 / 丙 | 10 幣 乙＋丙（成本加倍） | 每年交易 BTC / 10 幣 | 照同一套篩選 |", "|---|---|---|---|---|---|---|---|"]
    def vrow(name, o):
        for R in RN:
            if "門檻" in name and R == "R3":
                continue
            x = o["rules"][R]
            t = x["trades_per_year"]
            V.append(f"| {name} | {RN[R]} | {s(x['BTC']['A']['sharpe'])} / {s(x['BTC']['B']['sharpe'])} / {s(x['BTC']['C']['sharpe'])} | {s(x['BTC']['BC']['sharpe_cost_x2'])} | "
                     f"{s(x['P10']['B']['sharpe'])} / {s(x['P10']['C']['sharpe'])} | {s(x['P10']['BC']['sharpe_cost_x2'])} | {t['BTC']:.0f} / {t['P10']:.0f} | {'會入選' if R in o['selected'] else '不會'} |")
        V.append(f"| {name} | 一直持有 | {s(o['hold']['BTC']['A']['sharpe'])} / {s(o['hold']['BTC']['B']['sharpe'])} / {s(o['hold']['BTC']['C']['sharpe'])} | {s(o['hold']['BTC']['BC']['sharpe_cost_x2'])} | "
                 f"{s(o['hold']['P10']['B']['sharpe'])} / {s(o['hold']['P10']['C']['sharpe'])} | {s(o['hold']['P10']['BC']['sharpe_cost_x2'])} | — | — |")
    for o in r["reference"]["read_hours"]:
        vrow(f"讀訊號改 {o['hour']:02d}:00", o)
    for o in r["reference"]["thresholds"]:
        vrow(f"門檻改 {int(o['hi'] * 100)}/{int(o['lo'] * 100)}", o)
    var = "\n".join(V)
    lk = r["leakcheck"]
    dl = lk["delay"]
    D = ["| 規則 | 對象 | 原本夏普 | 延後 24 小時 | 判定 |", "|---|---|---|---|---|"]
    for R in RN:
        for ob in ON:
            x = dl[R][ob]
            D.append(f"| {RN[R]} | {ON[ob]} | {s(x['sharpe_orig'])} | {s(x['sharpe_delayed'])} | {'正常' if x['pass'] else '**有問題**'} |")
    r1 = m["rules"]["R1"]
    rf = r1["random_flat"]
    yes = lambda b: "**對**" if b else "不對"
    frozen = m["frozen"]
    md = f"""# 第 5 輪｜把散戶多空比變成一條簡單規則｜結果

**結論：{'入選並凍結的是「' + RN[frozen] + '」。' if frozen else '沒有任何一條規則入選：L 以簡單規則做不起來。'}** R2、R3 各段成績都符合，但每年交易次數超過 60 次，被淘汰。
本輪沒有讀期末考（讀取 {r['holdout_reads']} 次）；資料只讀到 2024-12-31。規則、參數、篩選條件全部在跑之前寫定（見 `實作說明.md`），跑完沒有更改。
**這些成績來自已經看過的資料，只用來淘汰做不起來的規則，不是「有效」的證據。**

## 各段成績（扣成本後的夏普值）

{perf}

- ✓ / ✗：該格是否優於主要對手（R1 要高於同一格的「一直持有」；R2、R3 要大於 0）。
- 10 幣組合的甲段沒有資料：其他幣的官方多空比檔案從 2021-12 才開始。事前定的主要讀法把這一格當作「不符」。
- 2022 年只有 7 ～ 12 月有訊號，不列入篩選；**R1 在這半年的 BTC 上比一直持有差**（{s(r1['perf']['BTC']['y2022']['sharpe'])} 對 {s(H['BTC']['y2022']['sharpe'])}）。

## 篩選

{screen}

- 另一種讀法（只看有資料的 5 格）下入選的也是：{'、'.join(RN[x] for x in m['selected_available_only']) or '無'}。兩種讀法結論相同。
- 隨機空手（空手比例、進出次數與 R1 相同，只有時機隨機，1,000 次）：BTC 上 R1 贏過其中 {rf['BTC']['share_below_actual'] * 100:.0f}%；10 幣組合上贏過 {rf['P10']['share_below_actual'] * 100:.0f}%。
- 每年交易次數 ＝ 部位有變動的天數（進場、出場各算一次）。

## 參考項目（不影響篩選）

### 報酬、回落、在場時間
{act}

### 換讀訊號時點、換門檻（只看穩不穩，不據此更換參數）
{var}

各格是扣成本後的夏普值。R1 換時點、換成 70 門檻結果相近；換成 90 門檻時 BTC 乙段略輸一直持有（主要讀法下不會入選；只看有資料的格子則會）。

## 防偷看檢查
- 截斷測試：訊號抽 {lk['truncation']['signal']['n_tested']} 個、部位抽 {lk['truncation']['position']['n_tested']} 個（11 個幣都有抽到），不一致 {lk['truncation']['signal']['n_mismatch']} 與 {lk['truncation']['position']['n_mismatch']} 個。
- 打亂測試：{lk['shuffle']['n_runs']} 次中「至少一條規則入選」{lk['shuffle']['runs_with_any_selected']} 次（另一種讀法 {lk['shuffle']['runs_with_any_selected_available_only']} 次）。
- 延遲測試（訊號多延後 24 小時，甲＋乙＋丙合計）：

{chr(10).join(D)}

- 同一設定檔連跑兩次，結果檔完全相同。

## 事前預測對錯
| 預測 | 事前把握 | 結果 |
|---|---|---|
| 至少一條規則入選 | 四成 | {yes(bool(m['selected']))} |
| 入選的是 R1 | 五成五 | {yes(frozen == 'R1')} |
| R1 在 BTC 乙＋丙扣成本後夏普值高於一直持有 | 五成五 | {yes(r1['perf']['BTC']['BC']['sharpe'] > H['BTC']['BC']['sharpe'])}（{s(r1['perf']['BTC']['BC']['sharpe'])} 對 {s(H['BTC']['BC']['sharpe'])}） |
| R2 在 BTC 乙＋丙扣成本後夏普值為正 | 四成五 | {yes(m['rules']['R2']['perf']['BTC']['BC']['sharpe'] > 0)}（{s(m['rules']['R2']['perf']['BTC']['BC']['sharpe'])}） |
| 打亂測試 20 次中「至少一條入選」不超過 3 次 | 七成 | {yes(lk['shuffle']['runs_with_any_selected'] <= 3)}（{lk['shuffle']['runs_with_any_selected']} 次） |

## 試驗次數
主要 {r['ledger']['main']} 條規則；參考 {r['ledger']['robust']} 個；合計 {r['ledger']['total']} 個。
"""
    (HERE / "結果.md").write_text(md)
    (HERE / "output" / "main" / "結果.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
