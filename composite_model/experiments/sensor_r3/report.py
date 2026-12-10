"""第 3 輪報告排版：只讀 output/main/結果.json，不做任何計算上的新檢定。
python -m experiments.sensor_r3.report
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
OUT = HERE / "output" / "main"
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if Path(FONT).exists():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = ["0–20", "20–40", "40–60", "60–80", "80–100"]
YCOL = {"2022": ORANGE, "2023": AQUA, "2024": YELLOW}
BP = 1e4


def f(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ydiff(x, yr):
    v = x["yearly"].get(yr)
    return None if v is None else v.get("diff")


def small_charts(r):
    rows = r["census"]["ret24"]
    nm = {q["key"]: q["name"] for q in r["features"]}
    fig, axes = plt.subplots(5, 4, figsize=(15, 16), sharey=True)
    for i, (ax, x) in enumerate(zip(axes.ravel(), rows)):
        m = [x["means"][str(k)] for k in range(5)]
        ax.bar(range(5), [v * BP if v is not None else 0 for v in m], width=0.62, color=BLUE,
               label="檢定期間合計", zorder=2)
        for yr, c in YCOL.items():
            y = x["yearly"].get(yr)
            if not y or not y.get("means"):
                continue
            v = [y["means"].get(str(k)) for k in range(5)]
            if any(q is None for q in v):
                continue
            used = int(yr) in x["years_used"] and y.get("diff") is not None
            ax.plot(range(5), [q * BP for q in v], color=c, lw=1.6, marker="o", ms=5,
                    mec="white", mew=1, label=yr, zorder=3, ls="-" if used else ":")
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_title(f"{i+1}. {nm[x['feature']]}\n{x['verdict']}（差距 {f(x['diff']*BP,0)} 基點，p={x['p']:.2f}）",
                     fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(5)); ax.set_xticklabels(GROUPS, fontsize=8, color=INK2)
        ax.tick_params(axis="y", labelsize=8, colors=INK2, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylim(-150, 150)
        if i % 4 == 0:
            ax.set_ylabel("接下來 24 小時平均報酬（基點）", fontsize=9, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1][:1] + h[:-1], l[::-1][:1] + l[:-1], loc="upper left", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.005, 0.966))
    fig.suptitle("20 個特徵：依「過去 180 天排名百分位」分五組，各組接下來 24 小時的平均報酬（未扣成本）",
                 fontsize=14, color=INK, x=0.01, ha="left", y=0.992)
    fig.text(0.01, 0.972, "橫軸是百分位分組；藍柱是 2022–2024 檢定期間合計，線是各年。虛線的年份資料不完整、不列入檢定。"
             "縱軸固定在 ±150 基點，超出的點畫在圖外（數字見結果表）。一次來回成本 14 基點。",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(OUT / "小圖_20個特徵.png", dpi=110, facecolor="white")
    plt.close(fig)


def corr_chart(r):
    M = np.array(r["corr"]["matrix"], float)
    nm = {q["key"]: q["name"] for q in r["features"]}
    names = [f"{i+1}. {nm[k]}" for i, k in enumerate(r["corr"]["names"])]
    names = [n.replace("持倉量 24 小時變化率 × 過去 24 小時報酬的正負號", "持倉變化 × 報酬正負號").replace("（過去 24 小時）", "") for n in names]
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#eeeeee", BLUE])
    fig, ax = plt.subplots(figsize=(13, 10.5))
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(20)); ax.set_xticklabels([str(i+1) for i in range(20)], fontsize=9, color=INK2)
    ax.set_yticks(range(20)); ax.set_yticklabels(names, fontsize=9, color=INK)
    for i in range(20):
        for j in range(20):
            if i != j and np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.1f}".replace("0.", ".").replace("-.0", ".0"), ha="center", va="center",
                        fontsize=7, color="white" if abs(M[i, j]) > 0.6 else INK)
    ax.set_xticks(np.arange(-.5, 20, 1), minor=True); ax.set_yticks(np.arange(-.5, 20, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
    ax.set_title("20 個特徵之間的等級相關（2022–2024；藍 = 同向，橘 = 反向）", fontsize=13, color=INK, loc="left", pad=12)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.93, bottom=0.05)
    fig.savefig(OUT / "相關矩陣.png", dpi=110, facecolor="white")
    plt.close(fig)


def table(r, target, unit_note):
    nm = {q["key"]: q["name"] for q in r["features"]}
    L = ["| # | 特徵 | 結論 | 最高組 − 最低組（基點） | p 值 | 校正後 p | 2022 / 2023 / 2024（基點） | 檢定年份 | 五組等級相關 | 整段平移 p（參考） | 參考期 2020-07～2021-12：差距 / p |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(r["census"][target]):
        ys = " / ".join(f(ydiff(x, y) * BP if ydiff(x, y) is not None else None, 0) for y in ("2022", "2023", "2024"))
        yrs = "三年" if len(x["years_used"]) == 3 and x["adjudicated"] else ("、".join(map(str, x["years_used"])) if x["adjudicated"] else "不足兩年")
        ref = x["reference"]
        rd = f(ref["diff"] * BP if ref.get("diff") is not None else None, 0)
        rp = f(ref.get("p"), 2, False)
        v = x["verdict"]
        v = f"**{v}**" if v in ("通過", "值得追蹤") else v
        L.append(f"| {i+1} | {nm[x['feature']]} | {v} | {f(x['diff']*BP,0)} | {x['p']:.3f} | {f(x['p_adjusted'],3,False)} | {ys} | {yrs} | {f(x['spearman'],1)} | {x['p_shift']:.3f} | {rd} / {rp} |")
    return "\n".join(L)


def main():
    r = json.loads((OUT / "結果.json").read_text())
    small_charts(r); corr_chart(r)
    nm = {q["key"]: q["name"] for q in r["features"]}
    idx = {q["key"]: i + 1 for i, q in enumerate(r["features"])}
    s = r["summary"]; lk = r["leakcheck"]; sh = lk["shuffle"]
    main_rows = r["census"]["ret24"]
    passed = [x for x in main_rows if x["verdict"] == "通過"]
    watch = [x for x in main_rows if x["verdict"] == "值得追蹤"]
    price_pass = [x for x in main_rows[:7] if x["verdict"] == "通過"]
    M = np.array(r["corr"]["matrix"], float); keys = r["corr"]["names"]
    pairs = sorted([(abs(M[i, j]), M[i, j], keys[i], keys[j]) for i in range(20) for j in range(i + 1, 20)
                    if np.isfinite(M[i, j]) and abs(M[i, j]) >= 0.7], reverse=True)
    runs = [(q["n_bh_significant"], q["n_pass"]) for q in sh["runs"]]
    md = [f"""# 第 3 輪｜感測器普查｜結果

**結論：17 個作裁定的特徵，通過 {s['ret24']['n_pass']} 個、值得追蹤 {s['ret24']['n_watch']} 個、未通過 {17 - s['ret24']['n_pass'] - s['ret24']['n_watch']} 個；另有 3 個因資料不足只報數字、不作裁定。**
期末考未解鎖（讀取 {r['holdout_reads']} 次）；資料只讀到 2024-12-31。規則全部在跑之前寫定（見 `實作說明.md`），跑完沒有更改。

- 值得追蹤：{'、'.join(f"第 {idx[x['feature']]} 個 {nm[x['feature']]}（差距 {f(x['diff']*BP,0)} 基點，原始 p = {x['p']:.3f}，校正後 {x['p_adjusted']:.2f}）" for x in watch) or '無'}。
- 「值得追蹤」的意思是：單看它自己有訊號的樣子、各年方向一致，但 17 個一起比的時候，這種程度靠運氣也會出現，還不能算數。

## 主要結果：接下來 24 小時報酬（未扣成本）

差距 ＝ 排名最高的五分之一時段，減排名最低的五分之一時段，接下來 24 小時的平均報酬。1 基點 ＝ 0.01%。一次來回成本 14 基點。

{table(r, 'ret24', '')}

讀表注意：
- 「校正後 p」是 17 個一起做偽發現率校正後的數字，要低於 0.10 才算顯著。
- 第 12、13、15 個（大戶多空比相關）因官方檔案 2022 年幾乎整年空白，完整年度只有 2024，**只報數字、不作裁定**；表中 2023 的數字只涵蓋下半年。
- 第 14 個（全體帳戶多空比）檢定期間是 2023、2024 兩年；2022 那一欄只有下半年資料、不列入檢定，方向與另兩年相反。
- 「整段平移 p」是對變化很慢的特徵比較嚴格的另一種算法，只當參考。

## 參考（不作裁定）

### 接下來 72 小時報酬
校正後顯著 {s['ret72']['n_bh_significant']} 個；照同一套條件會算「通過」的 {s['ret72']['n_pass']} 個。

{table(r, 'ret72', '')}

### 接下來 24 小時實現波動
校正後顯著 {s['vol24']['n_bh_significant']} 個（其中各年方向一致的 {s['vol24']['n_pass']} 個）。
注意這個檢定只比「最高組 − 最低組」，像趨勢強度這種「兩頭都高、中間低」的關係它量不到。

{table(r, 'vol24', '')}

### 特徵之間的相關（|相關| ≥ 0.7 的配對）
{chr(10).join(f"- 第 {idx[a]} 個 {nm[a]} 與第 {idx[b]} 個 {nm[b]}：{v:+.2f}" for _, v, a, b in pairs) or '- 無'}

全表見 `相關矩陣.png`。

## 防偷看檢查
- 截斷測試：抽 {lk['truncation']['n_tested']} 個時點重算全部 20 個特徵，不一致 {lk['truncation']['n_mismatch']} 個。{'通過' if lk['truncation']['pass'] else '未通過'}。
- 打亂測試：把報酬以週為單位打亂後重跑整個普查 {sh['n_runs']} 次。出現至少一個「校正後顯著」的有 {sh['runs_with_any_bh_significant']} 次（事前定的異常門檻是 {sh['flag_if_runs_with_any_at_least']} 次）；{sh['total_tests']} 個檢定中原始 p < 0.05 的有 {sh['total_raw_p_below_0.05']} 個（{sh['total_raw_p_below_0.05']/sh['total_tests']*100:.1f}%，理論值 5%）。{'通過' if sh['pass'] else '未通過'}。
- 每次（校正後顯著數, 完整通過數）：{'、'.join(f'({a},{b})' for a, b in runs)}。
- 同一設定檔連跑兩次，結果檔完全相同。

## 事前預測對錯
| 預測 | 事前把握 | 結果 |
|---|---|---|
| 通過的特徵數：0 個 | 五成五 | **對**（{len(passed)} 個） |
| 通過 1 到 2 個 | 三成五 | 不對 |
| 通過 3 個以上 | 一成 | 不對 |
| 若有通過，最可能出自資金費率水位、溢價指數、大戶與散戶的落差 | — | 沒有通過的。這三個的原始 p 分別是 {main_rows[3]['p']:.2f}、{main_rows[15]['p']:.2f}、{main_rows[14]['p']:.2f}（最後一個不作裁定） |
| 價格類 7 個全部未通過 | 七成五 | {'**對**' if not price_pass else '不對'}（都不是「通過」；其中第 6 個主動買賣量差 24 小時是「值得追蹤」） |
| 對後續波動有顯著關係的特徵超過 12 個 | 八成五 | **不對**（17 個中 {s['vol24']['n_bh_significant']} 個） |
| 持倉量與多空比的歷史起點晚於 2021 年底 | 五成 | **不對**（官方檔案從 2020-09-01 起）；但大戶兩個比值在 2022 年幾乎整年空白，實際效果接近 |

## 試驗次數
主要 {r['ledger']['main']} 個（其中 17 個作裁定，已含在校正內）；參考 {r['ledger']['robust']} 個；合計 {r['ledger']['total']} 個。主要結論只看主要的。

## 圖
- `小圖_20個特徵.png`：每個特徵五組的平均後續報酬（合計與分年）。
- `相關矩陣.png`
"""]
    (OUT / "結果.md").write_text("\n".join(md))
    (HERE / "結果.md").write_text("\n".join(md).replace("`小圖_20個特徵.png`", "`output/main/小圖_20個特徵.png`").replace("`相關矩陣.png`", "`output/main/相關矩陣.png`"))
    print("ok")


if __name__ == "__main__":
    main()
