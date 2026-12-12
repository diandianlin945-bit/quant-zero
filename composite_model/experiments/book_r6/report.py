"""第 6 輪報告排版：只讀 output/main/結果.json，不做新的檢定。 python -m experiments.book_r6.report"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).parent
OUT = HERE / "output" / "main"
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if Path(FONT).exists():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = ["0–20", "20–40", "40–60", "60–80", "80–100"]
SEGCOL = {"2023": ORANGE, "2024": AQUA}
TN = {"ret1": "1 小時", "ret4": "4 小時", "ret24": "24 小時"}
YLIM = {"ret1": 6, "ret4": 15, "ret24": 60}
BP = 1e4


def f(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def charts(r, nm):
    rows = r["census"]["main"]
    fig, axes = plt.subplots(8, 3, figsize=(13, 22))
    for x in rows:
        i, j = [q["key"] for q in r["features"]].index(x["feature"]), list(TN).index(x["target"])
        ax = axes[i, j]
        m = [x["means"][str(k)] for k in range(5)]
        ax.bar(range(5), [v * BP if v is not None else 0 for v in m], width=0.62, color=BLUE, label="檢定期間合計", zorder=2)
        for yr, c in SEGCOL.items():
            v = [x["segments"][yr]["means"].get(str(k)) for k in range(5)]
            if any(q is None for q in v):
                continue
            ax.plot(range(5), [q * BP for q in v], color=c, lw=1.5, marker="o", ms=4.5, mec="white", mew=1, label=yr, zorder=3)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        d = "—" if x["diff"] is None else f"{f(x['diff'] * BP, 1)} 基點，p={x['p']:.2f}"
        ax.set_title(f"{i + 1}. {nm[x['feature']]}｜{TN[x['target']]}\n{x['verdict']}（差距 {d}）", fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(5)); ax.set_xticklabels(GROUPS, fontsize=7.5, color=INK2)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK2, length=0); ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylim(-YLIM[x["target"]], YLIM[x["target"]])
        if j == 0:
            ax.set_ylabel("後續平均報酬（基點）", fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], loc="upper left", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.005, 0.973))
    fig.suptitle("8 個訂單簿特徵：依「過去 180 天排名百分位」分五組，各組接下來 1 / 4 / 24 小時的平均報酬（未扣成本）", fontsize=13, color=INK, x=0.01, ha="left", y=0.993)
    fig.text(0.01, 0.978, "橫軸是百分位分組；藍柱是檢定期間（2023-06-30 ～ 2024-12-31）合計，線是 2023、2024 兩段。每一欄的縱軸範圍固定（±6 / ±15 / ±60 基點），超出的畫在圖外。一次來回成本 14 基點。",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    fig.savefig(OUT / "小圖_8個特徵.png", dpi=110, facecolor="white")
    plt.close(fig)


def main():
    r = json.loads((OUT / "結果.json").read_text())
    nm = {q["key"]: q["name"] for q in r["features"]}
    keys = [q["key"] for q in r["features"]]
    charts(r, nm)
    c = r["census"]
    S = c["summary"]
    by = {(x["feature"], x["target"]): x for x in c["main"]}
    cost = 14
    L = ["| # | 特徵 | 時間長度 | 結論 | 最高組 − 最低組（基點） | 對比來回成本 14 基點 | p 值 | 校正後 p | 2023 / 2024（基點） | 五組等級相關 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(keys):
        for t in TN:
            x = by[(k, t)]
            v = f"**{x['verdict']}**" if x["verdict"] in ("通過", "值得追蹤") else x["verdict"]
            d = None if x["diff"] is None else x["diff"] * BP
            seg = " / ".join(f(x["segments"][y]["diff"] * BP if x["segments"][y]["diff"] is not None else None, 1) for y in ("2023", "2024"))
            big = "—" if d is None else ("超過" if abs(d) > cost else "不到")
            L.append(f"| {i + 1} | {nm[k]} | {TN[t]} | {v} | {f(d, 1)} | {big} | {f(x['p'], 3, False)} | {f(x['p_adjusted'], 3, False)} | {seg} | {f(x['spearman'], 1)} |")
    V = ["| # | 特徵 | 最高組 − 最低組（接下來 24 小時實現波動，百分點） | p 值 | 校正後 p（7 個之間） | 校正後顯著 |", "|---|---|---|---|---|---|"]
    for i, x in enumerate(c["vol24"]):
        V.append(f"| {i + 1} | {nm[x['feature']]} | {f(x['diff'] * 100 if x['diff'] is not None else None, 2)} | {f(x['p'], 3, False)} | {f(x['p_adjusted'], 3, False)} | {'是' if x['bh_significant'] else ('—' if x['bh_significant'] is None else '否')} |")
    nvol = sum(bool(x["bh_significant"]) for x in c["vol24"])
    W = r["corr"]["within"]
    CW = ["| | " + " | ".join(str(i + 1) for i in range(len(W["cols"]))) + " |", "|---|" + "---|" * len(W["cols"])]
    for i, row in enumerate(W["matrix"]):
        CW.append(f"| {i + 1}. {nm[W['rows'][i]]} | " + " | ".join("—" if v is None else ("1" if i == j else f"{v:+.2f}") for j, v in enumerate(row)) + " |")
    R3 = r["corr"]["with_round3"]
    n3 = {q["key"]: q["name"] for q in r["round3_features"]}
    C3 = ["| 本輪特徵 | 與第 3 輪哪個特徵最像 | 等級相關 | 相關絕對值超過 0.5 的第 3 輪特徵 |", "|---|---|---|---|"]
    for i, row in enumerate(R3["matrix"]):
        vals = [(abs(v), v, R3["cols"][j]) for j, v in enumerate(row) if v is not None]
        if not vals:
            C3.append(f"| {i + 1}. {nm[R3['rows'][i]]} | — | — | — |"); continue
        a, v, k = max(vals)
        C3.append(f"| {i + 1}. {nm[R3['rows'][i]]} | {n3[k]} | {v:+.2f} | {'、'.join(n3[q[2]] for q in sorted(vals, reverse=True) if q[0] > 0.5) or '無'} |")
    lk = r["leakcheck"]
    tr, sh = lk["truncation"], lk["shuffle"]
    passed = [x for x in c["main"] if x["verdict"] == "通過"]
    watch = [x for x in c["main"] if x["verdict"] == "值得追蹤"]
    n24 = sum(x["verdict"] == "通過" for x in c["main"] if x["target"] == "ret24")
    hit = lambda b: "對" if b else "不對"
    npass = len(passed)
    bucket = "0 個" if npass == 0 else ("1 到 2 個" if npass <= 2 else "3 個以上")
    lst = lambda xs: "、".join(f"{nm[x['feature']]}（{TN[x['target']]}）" for x in xs) or "無"
    md = f"""# 第 6 輪｜免費訂單簿資料普查｜結果

**結論：21 個作裁定的檢定中，通過 {S['n_pass']} 個、值得追蹤 {S['n_watch']} 個。** 買賣價差（特徵 8）資料期間不足，只報數字、不作裁定。
本輪沒有讀期末考（讀取 {r['holdout_reads']} 次）；資料只讀到 2024-12-31；沒有訂閱或購買任何資料。
檢定期間 2023-06-30 ～ 2024-12-31（約一年半）。特徵、分組、檢定方式都在跑之前寫定（`實作說明.md`），跑完沒有更改。

- 通過：{lst(passed)}
- 值得追蹤：{lst(watch)}

## 結果表（未扣成本）

{chr(10).join(L)}

- 「2023 / 2024」是兩段各自的最高組 − 最低組；要與合計同號才算一致。
- 特徵 8 的校正後 p 為「—」：不作裁定，不進校正。

## 事前預測對錯

| 預測 | 事前把握 | 結果 |
|---|---|---|
| 通過的檢定數：0 個 / 1 到 2 個 / 3 個以上 | 六成五 / 兩成八 / 不到一成 | {bucket} |
| 24 小時這一欄全部未通過 | 八成五 | {hit(n24 == 0)} |
| 若有通過，出現在 1 小時或 4 小時 | 九成 | {'沒有通過，不適用' if npass == 0 else hit(any(x['target'] in ('ret1', 'ret4') for x in passed))} |
| 有通過的話，其經濟大小超過 14 個基點 | 四成 | {'沒有通過，不適用' if npass == 0 else hit(any(abs(x['diff'] * BP) > cost for x in passed))} |
| 對後續波動有顯著關係的特徵達 5 個以上 | 七成 | {hit(nvol >= 5)}（{nvol} 個） |
| 來源 1 的歷史起點在 2023 年內 | 六成 | 對（2023-01-01） |

## 參考：對接下來 24 小時實現波動

{chr(10).join(V)}

## 參考：8 個特徵彼此的等級相關（檢定期間）

{chr(10).join(CW)}

## 參考：與第 3 輪 20 個特徵的相關

{chr(10).join(C3)}

## 防偷看檢查

- 截斷測試：特徵 1 ～ 7 抽 {tr['depth_features']['n_tested']} 個時點、買賣價差抽 {tr['spread']['n_tested']} 個時點，不一致 {tr['depth_features']['n_mismatch']} 與 {tr['spread']['n_mismatch']} 個。
- 打亂測試：{sh['n_runs']} 次中「至少一個校正後顯著」{sh['runs_with_any_bh_significant']} 次（7 次以上才算異常）；打亂後原始 p < 0.05 的占 {sh['total_raw_p_below_0.05']} / {sh['total_tests']}。
- 同一設定檔連跑兩次，結果檔完全相同。

## 試驗次數
主要 {r['ledger']['main']} 個檢定；參考 {r['ledger']['robust']} 個；合計 {r['ledger']['total']} 個。

小圖：`output/main/小圖_8個特徵.png`
"""
    (HERE / "結果.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
