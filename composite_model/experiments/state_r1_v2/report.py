"""結果表與圖（規格 2.9）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from cm.timeutil import to_dt, to_ms

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RAMP = {2: ["#84b9f3", "#1b64be"], 3: ["#84b9f3", "#2370cd", "#0e3d7e"], 4: ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
        5: ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]}
NAMES = {"opt1": "選項 1｜人工規則（4 格）", "opt2": "選項 2｜隱藏狀態模型（3 個狀態）", "opt3": "選項 3｜高斯混合分群（4 個群）"}
RULE_LABELS = ["弱趨勢・低波動", "強趨勢・低波動", "弱趨勢・高波動", "強趨勢・高波動"]
CH = {"trend": "追趨勢", "rev": "逆勢", "flat": "空手", "half": "兩者各半", "bh": "買進持有", "switch": "依狀態切換"}


def figures(ctx, states, out_dir, cfg):
    close = ctx.bars["close"].reindex(states.index)
    ok = close.notna().values
    t = mdates.date2num(to_dt(states.index.values[ok]).tz_localize(None).to_pydatetime())
    y = np.log10(close.values[ok])
    pts = np.column_stack([t, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    bounds = [(k, mdates.date2num(to_dt([ctx.P[k].start_ms])[0].tz_localize(None).to_pydatetime())) for k in ("val", "test") if k in ctx.P]
    for name in cfg["methods"]["main"]:
        s = states[name].values[ok].astype(float)
        k = int(np.nanmax(s)) + 1
        colors = CAT if name == "opt1" else RAMP[k]
        labels = RULE_LABELS if name == "opt1" else [f"狀態 {i}" + ("（波動最低）" if i == 0 else "（波動最高）" if i == k - 1 else "") for i in range(k)]
        cmap = ListedColormap(colors)
        cmap.set_under("#cfcfcf")
        fig = plt.figure(figsize=(14, 5.2), dpi=150)
        gs = fig.add_gridspec(2, 1, height_ratios=[10, 1], hspace=0.0)
        ax = fig.add_subplot(gs[0])
        lc = LineCollection(segs, cmap=cmap, linewidths=1.3)
        lc.set_array(s[:-1])
        lc.set_clim(-0.5, k - 0.5)
        ax.add_collection(lc)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(y.min() - 0.03, y.max() + 0.13)
        ticks = [k_ for k_ in (5000, 10000, 20000, 30000, 50000, 80000, 120000) if y.min() - 0.03 <= np.log10(k_) <= y.max() + 0.13]
        ax.set_yticks(np.log10(ticks))
        ax.set_yticklabels([f"{k_:,}" for k_ in ticks], color=INK2, fontsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        h = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels)] + [Patch(facecolor="#cfcfcf", label="不可用（空手）")]
        ax.legend(handles=h, loc="lower right", ncol=len(h), frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.2, columnspacing=1.2)
        bx = fig.add_subplot(gs[1], sharex=ax)
        bx.imshow(s[None, :], aspect="auto", cmap=cmap, vmin=-0.5, vmax=k - 0.5, extent=[t[0], t[-1], 0, 1], interpolation="nearest")
        bx.set_yticks([])
        for sp in bx.spines.values():
            sp.set_visible(False)
        for kname, xb in bounds:
            if t[0] < xb < t[-1]:
                for a in (ax, bx):
                    a.axvline(xb, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
                ax.text(xb, y.max() + 0.12, " " + {"val": "驗證期開始", "test": "期末考開始"}[kname], color=INK2, fontsize=9.5, va="top")
        bx.xaxis.set_major_locator(mdates.YearLocator())
        bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        bx.tick_params(axis="x", colors=INK2, labelsize=9, length=3)
        ax.set_title(f"BTC 價格與當下判定的狀態｜{NAMES[name]}（每小時；價格為對數刻度，USDT）", loc="left", fontsize=13, color=INK, pad=10)
        fig.savefig(out_dir / f"狀態圖_{name}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _pct(x, n=2):
    return f"{100 * x:+.{n}f}%"


def tables(res, cfg, desc):
    T, Rv = cfg["strategies"]["main"]["trend"], cfg["strategies"]["main"]["rev"]
    L = []
    opp = res["opponents"][f"T{T}|R{Rv}"]
    L += ["## 對手在期末考的成績（主要打法，扣成本）", "", "| 對手 | 夏普值 | 期間總報酬 | 最大回落 | 成本加倍後夏普值 |", "|---|---|---|---|---|"]
    for c in ("bh", "trend", "rev", "half"):
        a, b = opp["1"][c], opp["2"][c]
        L.append(f"| {CH[c]} | {a['sharpe']:+.2f} | {_pct(a['total_return'], 1)} | {_pct(a['max_drawdown'], 1)} | {b['sharpe']:+.2f} |")
    L += ["", "## 主要版本", "", "| 方法 | 對照表（狀態→打法） | 驗證期門檻 | 尺 A | 尺 B | 持續時間中位數 | 成本加倍後結論改變？ |", "|---|---|---|---|---|---|---|"]
    for vid, r in res["variants"].items():
        if r["role"] != "main":
            continue
        g, a, b = r["gate"]["1"], r["A"]["1"], r["B"]["1"]
        tab = "、".join(f"{s}→{CH[c]}" for s, c in r["table"].items())
        gs = f"{'過' if g['pass'] else '不過'}（切換 {g['sharpe_val']['switch']:+.2f} vs 最佳對手 {CH[g['best_opponent_val']]} {g['sharpe_val'][g['best_opponent_val']]:+.2f}）"
        As = f"**{a['verdict']}**（比了 {a['n_comparisons']} 組；顯著 {a['n_significant']}；顯著且方向一致 {a['n_significant_and_consistent']}）"
        if b["entered_test"]:
            Bs = f"**{b['verdict']}**（{b['sharpe']:+.2f} vs {CH[b['best_opponent']]} {b['best_opponent_sharpe']:+.2f}；差 {b['diff']:+.2f}，區間 {b['ci95'][0]:+.2f}～{b['ci95'][1]:+.2f}）"
        else:
            Bs = f"**{b['verdict']}**（{b['reason']}）"
        ch = "、".join(f"尺 {k}：{r['A' if k == 'A' else 'B']['1']['verdict']}→{r['A' if k == 'A' else 'B']['2']['verdict']}" for k in ("A", "B") if r["cost_x2_changes"][k]) or "沒有改變"
        L.append(f"| {NAMES[r['method']]} | {tab} | {gs} | {As} | {Bs} | {r['duration_test']['median']:.0f} 小時{' ✔' if r['duration_ok'] else ' ✘ 太雜'} | {ch} |")
    L += ["", "## 尺 A 細節（主要版本；接下來 24 小時的扣成本報酬，各狀態平均）", ""]
    for vid, r in res["variants"].items():
        if r["role"] != "main":
            continue
        a = r["A"]["1"]
        L += [f"### {NAMES[r['method']]}", "", "| 狀態 | 期末考小時數 | 追趨勢 | 逆勢 | 接下來 24 小時波動 |", "|---|---|---|---|---|"]
        for s in sorted(a["state_hours"], key=int):
            L.append(f"| {s} | {a['state_hours'][s]:,} | {_pct(a['state_means']['trend'][s], 3)} | {_pct(a['state_means']['rev'][s], 3)} | {100 * a['state_means']['vol'][s]:.2f}% |")
        sig = [p for p in a["pairs"] if p["metric"] != "vol" and p["eligible"] and p["significant"]]
        L += [""] + [f"- 顯著的一對：狀態 {p['i']} vs {p['j']}（{CH[p['metric']]}）差 {_pct(p['diff'], 3)}，區間 {_pct(p['ci95'][0], 3)}～{_pct(p['ci95'][1], 3)}；"
                     f"驗證期差 {_pct(p['val_diff'], 3) if p['val_diff'] is not None else '無'} → 方向{'一致' if p['consistent'] else '不一致'}" for p in sig]
        L += ([] if sig else ["- 沒有任何一對在追趨勢或逆勢報酬上顯著不同。"]) + [f"- 波動分得出來：{'是' if a['vol_separates'] else '否'}" + (f"；出現不足 300 小時的狀態：{a['states_under_min_hours']}" if a["states_under_min_hours"] else ""), ""]
    L += ["## 每個狀態的樣子（期末考期間）", ""]
    for m, d in desc.items():
        L += [f"### {NAMES[m]}", "", "| 狀態 | 佔比 | 平均每小時波動 | 平均趨勢強度（絕對值） | 趨勢方向平均 | 資金費率水位（每 8 小時） | 平均持續 |", "|---|---|---|---|---|---|---|"]
        for s, x in sorted(d.items(), key=lambda kv: int(kv[0])):
            lab = f"{s}（{RULE_LABELS[int(s)]}）" if m == "opt1" else str(s)
            L.append(f"| {lab} | {100 * x['share']:.0f}% | {x['vol_hourly_pct']:.2f}% | {x['abs_trend_strength']:.2f} | {x['trend_strength']:+.2f} | {x['funding_pct_per_8h']:+.4f}% | {x['mean_duration_hours']:.0f} 小時 |")
        L.append("")
    L += ["## 機器學習有沒有加分", ""]
    for m, x in res["ml_bonus"].items():
        d = x["vs_opt1_test"]
        L.append(f"- {NAMES[m]}：{'有' if x['bonus'] else '沒有'}" + (f"（期末考夏普值差 {d['diff']:+.2f}，區間 {d['ci95'][0]:+.2f}～{d['ci95'][1]:+.2f}）" if d else "（未能在期末考與選項 1 比較）"))
    L += ["", "## 穩健性版本（只當參考，不參與結論）", "", "| 版本 | 驗證期門檻 | 尺 A | 尺 B | 持續時間中位數 |", "|---|---|---|---|---|"]
    for vid, r in res["variants"].items():
        if r["role"] == "main":
            continue
        b = r["B"]["1"]
        Bs = f"{b['verdict']}（{b['sharpe']:+.2f} vs {b['best_opponent_sharpe']:+.2f}）" if b["entered_test"] else f"{b['verdict']}（未進期末考）"
        L.append(f"| {vid} | {'過' if r['gate']['1']['pass'] else '不過'} | {r['A']['1']['verdict']}（{r['A']['1']['n_significant_and_consistent']}/{r['A']['1']['n_comparisons']}） | {Bs} | {r['duration_test']['median']:.0f} 小時 |")
    return "\n".join(L) + "\n"
