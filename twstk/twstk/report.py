"""Telegram texts and markdown reports (Chinese)."""
from __future__ import annotations

import math
from typing import Dict

import pandas as pd

from . import config, paper


def _b(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.0f} bps"


def daily_message(signal_date: pd.Timestamp, picks: pd.DataFrame, L: pd.DataFrame,
                  today_events: Dict[str, int]) -> str:
    s = paper.summary(L)
    lines = [f"📈 F1 紙上前推｜{pd.Timestamp(signal_date):%Y-%m-%d} 收盤後", "下個交易日名單（各 1 萬元零股）："]
    for i, r in enumerate(picks.itertuples(index=False), 1):
        lines.append(f"{i}. {r.stock_id} {getattr(r, 'name', '')}  收 {r.close:g}  → {int(10000 // r.close)} 股")
    lines += [
        "",
        f"今日：進場 {today_events.get('entered', 0)}、跳過 {today_events.get('skipped', 0)}、"
        f"出場 {today_events.get('exited', 0)}、順延 {today_events.get('postponed', 0)}",
        f"累計已結算 {s['closed']} 筆（持有中 {s['open']}、待進場 {s['pending']}、跳過 {s['skipped']}）",
        f"  開盤進場   平均淨利 {_b(s['mean_net_open_bps'])}",
        f"  09:10零股  平均淨利 {_b(s['mean_net_odd_bps'])}",
        f"  收盤進場   平均淨利 {_b(s['mean_net_close_bps'])}",
        f"  零股價差中位數 {_b(s['odd_spread_median_bps']).replace('+', '')}（{s['odd_spread_n']} 次）",
        "（紙上紀錄，未下任何真單）",
    ]
    return "\n".join(lines)


def twenty_day_report(L: pd.DataFrame) -> str:
    s = paper.summary(L)
    closed = L[L["status"] == "closed"]
    first, last = L["signal_date"].min(), L["signal_date"].max()
    md = [
        "# 台股小資現股線・F1 紙上前推 20 個交易日回報",
        "",
        f"- 訊號日：{first} ～ {last}（已完整結算 {paper.settled_signal_days(L)} 天）",
        f"- 已結算 {s['closed']} 筆；跳過 {s['skipped']} 筆（開盤漲幅 ≥ 9.5% 或當天無成交）",
        f"- 成本：來回 {config.COST_ROUNDTRIP:.2%}（已扣）",
        "",
        "| 進場價 | 筆數 | 平均淨利 | t 值 |",
        "|---|---|---|---|",
    ]
    names = {"open": "開盤價", "odd": "09:10 零股第一次撮合", "close": "進場日收盤價"}
    for v in paper.VARIANTS:
        t = s[f"t_{v}"]
        t_txt = "—" if math.isnan(t) else f"{t:.2f}"
        md.append(f"| {names[v]} | {s[f'n_{v}']} | {_b(s[f'mean_net_{v}_bps'])} | {t_txt} |")
    md += [
        "",
        f"- 零股最佳買賣價差中位數（09:10 撮合後第一筆）：{_b(s['odd_spread_median_bps']).replace('+', '')}，樣本 {s['odd_spread_n']}",
        f"- 相對等權市場的超額（開盤進場，未扣成本）：{_b(s.get('mean_excess_open_bps'))}",
        "",
        "出場規則：與進場同一種價格（開盤→開盤、零股→零股、收盤→收盤），第 5 個交易日；",
        "出場日開盤跌停則順延。持有期間的除權息已計入。原始逐筆資料：~/twstk/paper/trades.csv",
    ]
    if len(closed):
        md += ["", "## 逐筆", "", closed[["signal_date", "stock_id", "name", "entry_date", "exit_date",
                                          "net_open_bps", "net_odd_bps", "net_close_bps",
                                          "entry_odd_spread_bps"]].to_markdown(index=False, floatfmt=".0f")]
    return "\n".join(md)


def _yearly_md(y: pd.DataFrame) -> str:
    if not len(y):
        return "（無）"
    t = pd.DataFrame({
        "年": y["year"].astype(int).astype(str), "筆數": y["trades"].astype(int).astype(str),
        "每筆淨利 bps": y["net_bps"].map(lambda v: f"{v:+.1f}"), "t": y["t_trade"].map(lambda v: f"{v:.2f}"),
        "超額 bps": y["excess_bps"].map(lambda v: f"{v:+.1f}"),
        "年報酬(近似)": y["sleeve_return"].map(lambda v: f"{v:+.1%}"),
        "年內最大回撤": y["max_drawdown"].map(lambda v: f"{v:.1%}")})
    return t.to_markdown(index=False)


def step2_markdown(res: Dict[str, Dict[str, float]], yearly: pd.DataFrame, verdict: Dict[str, object],
                   meta: Dict[str, object]) -> str:
    ref = config.reference()

    def row(k, label):
        r = res[k]
        rtxt = f"{ref[k]['net_bps']:+.0f} / t {ref[k]['t']}" if ref else "—"
        return (f"| {label} | {r['trades']} | {r['net_bps']:+.1f} | {r['t_trade']:.2f} | {r['t_nw']:.2f} | "
                f"{r.get('excess_bps', float('nan')):+.1f} | {r.get('excess_t_trade', float('nan')):.2f} | "
                f"{r['max_drawdown']:.1%} | {rtxt} |")

    md = [
        "# F1 用官方品質資料重跑（第 2 步）",
        "",
        f"- 資料：FinMind 日線（含下市股）＋除權息/減資還原；{meta.get('first_date')} ～ {meta.get('last_date')}",
        f"- 程式：原始 core.py / ml.py 指紋 {meta.get('code')}",
        "",
        "| 區間 | 筆數 | 每筆淨利 bps | t（逐筆） | t（日均 NW） | 超額 bps | 超額 t | 最大回撤 | 研究線參考 |",
        "|---|---|---|---|---|---|---|---|---|",
        row("research", "研究區 2017～2024-06"),
        row("holdout", "保留區 2024-07 起"),
        "",
        "## 年度",
        "",
        _yearly_md(yearly),
        "",
        "## 判定",
        "",
        "通過：與研究線方向一致，繼續第 3 步。" if verdict["ok"] else
        "**停止並回報**：\n" + "\n".join(f"- {x}" for x in verdict["issues"]),
        "",
        "說明：t（逐筆）把每筆視為獨立；t（日均 NW）用每天 5 檔的平均、Newey-West 修正 5 日重疊。",
        "最大回撤用「5 份資金輪替、出場日入帳」近似淨值計算。",
    ]
    return "\n".join(md)
