"""產出：狀態圖 + 結果摘要表。用法： python report.py dev | final"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import config as C
from data import load

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAT4 = ["#257de0", "#f47230", "#00b894", "#f2a600"]                 # 選項 1：四格（類別色）
RAMP = {3: ["#84b9f3", "#2370cd", "#0e3d7e"], 4: ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]}  # 波動低→高
PANELS = [
    ("opt1", "選項 1｜人工規則（4 格）", CAT4,
     ["弱趨勢・低波動", "強趨勢・低波動", "弱趨勢・高波動", "強趨勢・高波動"]),
    ("opt2", "選項 2｜隱藏狀態模型（3 個狀態，依波動由低到高編號）", RAMP[3],
     ["狀態 0（波動最低）", "狀態 1", "狀態 2（波動最高）"]),
    ("opt3", "選項 3｜高斯混合分群（4 個狀態，依波動由低到高編號）", RAMP[4],
     ["狀態 0（波動最低）", "狀態 1", "狀態 2", "狀態 3（波動最高）"]),
]


def figure(states, close, path, split=None):
    t = mdates.date2num(states.index.to_pydatetime())
    y = np.log10(close.reindex(states.index).values)
    fig = plt.figure(figsize=(14, 11.5), dpi=150)
    gs = fig.add_gridspec(6, 1, height_ratios=[10, 1.1] * 3, hspace=0.0)
    pts = np.column_stack([t, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    for r, (name, title, colors, labels) in enumerate(PANELS):
        s = states[name].values
        cmap = ListedColormap(colors)
        ax = fig.add_subplot(gs[2 * r])
        lc = LineCollection(segs, cmap=cmap, linewidths=1.3)
        lc.set_array(s[:-1].astype(float))
        lc.set_clim(-0.5, len(colors) - 0.5)
        ax.add_collection(lc)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(y.min() - 0.03, y.max() + 0.12)
        ticks = [20000, 30000, 50000, 80000, 120000]
        ticks = [k for k in ticks if y.min() - 0.03 <= np.log10(k) <= y.max() + 0.12]
        ax.set_yticks(np.log10(ticks))
        ax.set_yticklabels([f"{k:,}" for k in ticks], color=INK2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=4, y=0.88, x=0.01)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels)],
                  loc="lower right", ncol=len(colors), frameon=False, fontsize=9.5, labelcolor=INK,
                  handlelength=1.2, columnspacing=1.4)
        if split is not None:
            xs = mdates.date2num(pd.Timestamp(split).to_pydatetime())
            ax.axvline(xs, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
            if r == 0:
                ax.text(xs, y.max() + 0.1, " 期末考開始（2025-01-01）", color=INK2, fontsize=9.5, va="top")
                ax.text(xs, y.max() + 0.1, "開發期 ", color=INK2, fontsize=9.5, va="top", ha="right")
        # 狀態色帶
        bx = fig.add_subplot(gs[2 * r + 1], sharex=ax)
        bx.imshow(s[None, :], aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(colors) - 0.5,
                  extent=[t[0], t[-1], 0, 1], interpolation="nearest")
        bx.set_yticks([])
        for sp in bx.spines.values():
            sp.set_visible(False)
        if split is not None:
            bx.axvline(xs, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        bx.xaxis.set_major_locator(mdates.YearLocator())
        bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        bx.tick_params(axis="x", colors=INK2, labelsize=9, length=3, labelbottom=(r == 2))
        if r < 2:
            bx.set_position(bx.get_position())
    fig.suptitle("BTC 價格與三種方法判定的市場狀態（每小時；價格為對數刻度，單位 USDT）",
                 x=0.125, y=0.915, ha="left", fontsize=14, color=INK)
    fig.text(0.125, 0.075, "每條線的顏色與其下方色帶＝當下判定的狀態（只用當時已知的資料）。資料：幣安 BTCUSDT 永續合約 1 小時 K 線。",
             fontsize=9.5, color=INK2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pct(x, n=2):
    return f"{100 * x:+.{n}f}%"


def summary(res):
    """把結果整理成文字表（寫結果頁用）。"""
    L = []
    names = {"opt1": "選項1 人工規則", "opt2": "選項2 隱藏狀態", "opt3": "選項3 高斯混合"}
    L.append("== 對手（期末考）==")
    for k, v in res["opponents"].items():
        L.append(f"{k:6s} sharpe {v['sharpe']:+.2f}  total {pct(v['total_return'], 1)}  mdd {pct(v['max_drawdown'], 1)}")
    for n, m in res["methods"].items():
        a, b = m["ruler_a"], m["ruler_b"]
        L.append(f"\n== {names.get(n, n)}（k={m['k']}）  對照表 {res['tables'][n]}")
        L.append(f"持續時間中位數 test {m['duration_test']['median']}h / dev {m['duration_dev']['median']}h  ok={m['duration_ok']}")
        for s, v in a["states"].items():
            L.append(f"  狀態{s}: 佔比 {v['share']:.1%} 天數 {v['days_present']}  後24h波動 {v['mean_vol']:.4f}  "
                     f"追趨勢 {pct(v['mean_trend'], 3)}  逆勢 {pct(v['mean_rev'], 3)}")
        for p in a["pairs"]:
            if p["sig"] or p["metric"] != "vol":
                L.append(f"  pair {p['i']}-{p['j']} {p['metric']:5s} diff {p['diff']:+.5f} ci [{p['ci95'][0]:+.5f},{p['ci95'][1]:+.5f}]"
                         f" sig={p['sig']} bonf={p['sig_bonf']} elig={p['eligible']}")
        a7 = m["ruler_a_7d_block"]
        L.append(f"  尺A: pass={a['pass']} (顯著對數 {a['n_sig_pairs']}/{a['n_tests']})  波動可分={a['pass_vol']}  "
                 f"[參考] 校正後={a['pass_bonf_reference']}  7天區塊={a7['pass']}")
        L.append(f"  尺B: sharpe {b['sharpe']:+.2f} vs 最佳對手 {b['best_opponent']} {b['best_opponent_sharpe']:+.2f}  "
                 f"diff {b['diff']:+.2f} ci [{b['ci95'][0]:+.2f},{b['ci95'][1]:+.2f}] pass={b['pass']}  "
                 f"total {pct(b['stats']['total_return'], 1)} mdd {pct(b['stats']['max_drawdown'], 1)}  "
                 f"[參考 7天區塊 pass={m['ruler_b_7d_block']['pass']}]")
        if "vs_opt1" in m:
            v = m["vs_opt1"]
            L.append(f"  對選項1: diff {v['diff']:+.2f} ci [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] 明顯贏={v['sig_better']}")
    return "\n".join(L)


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "dev":
        d = load(C.DEV_DATA_CUTOFF)
        st = pd.read_csv(C.OUT_DIR / "dev" / "states_dev.csv.gz", index_col=0, parse_dates=True)
        figure(st, d["close"], C.OUT_DIR / "dev" / "狀態圖_開發期.png")
    else:
        d = load(None)
        st = pd.read_csv(C.OUT_DIR / "final" / "states_all.csv.gz", index_col=0, parse_dates=True)
        figure(st, d["close"], C.ROOT / "狀態圖.png", split=C.TEST_FIRST_DECISION)
        res = json.load(open(C.OUT_DIR / "final" / "final_results.json"))
        txt = summary(res)
        (C.OUT_DIR / "final" / "summary.txt").write_text(txt)
        print(txt)
