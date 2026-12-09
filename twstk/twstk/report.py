"""Telegram texts and markdown reports (Chinese)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import pandas as pd

from . import config, paper


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _b(x) -> str:
    return "—" if _nan(x) else f"{x:+.0f} bps"


def _pct(x) -> str:
    return "—" if _nan(x) else f"{x:.0%}"


def _f(x, fmt="{:.2f}") -> str:
    return "—" if _nan(x) else fmt.format(x)


VARIANT_NAMES = {"open": "開盤價", "odd": "09:10 零股第一次撮合", "close": "進場日收盤價"}


def daily_message(signal_date: pd.Timestamp, picks: pd.DataFrame, L: pd.DataFrame,
                  today_events: Dict[str, int], dt: Optional[dict] = None) -> str:
    s = paper.summary(L)
    lines = [f"📈 F1 紙上前推｜{pd.Timestamp(signal_date):%Y-%m-%d} 收盤後", "下個交易日名單（各 1 萬元零股）："]
    for i, r in enumerate(picks.itertuples(index=False), 1):
        close = getattr(r, "close", float("nan"))
        shares = int(config.NOTIONAL_PER_NAME // close) if close and close > 0 else 0
        lines.append(f"{i}. {r.stock_id} {getattr(r, 'name', '')}  收 {close:g}  → {shares} 股")
    lines += [
        "",
        f"今日：進場 {today_events.get('entered', 0)}、跳過 {today_events.get('skipped', 0)}、"
        f"出場 {today_events.get('exited', 0)}、順延 {today_events.get('postponed', 0)}",
        f"累計已結算 {s['closed']} 筆（持有中 {s['open']}、待進場 {s['pending']}、跳過 {s['skipped']}）",
        f"  開盤進場   平均淨利 {_b(s['mean_net_open_bps'])}",
        f"  09:10零股  平均淨利 {_b(s['mean_net_odd_bps'])}",
        f"  收盤進場   平均淨利 {_b(s['mean_net_close_bps'])}",
        f"  零股價差中位數 {_b(s['odd_spread_median_bps']).replace('+', '')}（{s['odd_spread_n']} 次）",
    ]
    if dt and dt.get("days"):
        lines.append(f"當沖先賣觀察：{dt['days']} 天 {dt['candidates']} 檔，"
                     f"可先賣 {_pct(dt.get('can_short_first_ratio'))}")
    lines.append("（紙上紀錄，未下任何真單）")
    return "\n".join(lines)


def milestone_report(L: pd.DataFrame, dt: dict, n_days: int) -> str:
    s = paper.summary(L)
    closed = L[L["status"] == "closed"]
    first, last = L["signal_date"].min(), L["signal_date"].max()
    kind = "期中檢查（不是真錢門檻）" if n_days < 60 else "真錢門檻（60 個交易日）"
    md = [
        f"# 台股小資現股線・F1 紙上前推 {n_days} 個交易日回報｜{kind}",
        "",
        f"- 訊號日：{first} ～ {last}（已完整結算 {paper.settled_signal_days(L)} 天）",
        f"- 已結算 {s['closed']} 筆；跳過 {s['skipped']} 筆（開盤漲幅 ≥ 9.5% 或當天無成交）",
        f"- 成本：來回 {config.COST_ROUNDTRIP:.2%}（已扣）",
        "",
        "## 第 3 步：三種進場價",
        "",
        "| 進場價 | 筆數 | 平均淨利 | t 值（逐筆） |",
        "|---|---|---|---|",
    ]
    for v in paper.VARIANTS:
        md.append(f"| {VARIANT_NAMES[v]} | {s[f'n_{v}']} | {_b(s[f'mean_net_{v}_bps'])} | {_f(s[f't_{v}'])} |")
    md += [
        "",
        f"- 零股最佳買賣價差中位數（09:10 撮合後第一筆）：{_b(s['odd_spread_median_bps']).replace('+', '')}，樣本 {s['odd_spread_n']}",
        f"- 相對等權市場的超額（開盤進場，未扣成本）：{_b(s.get('mean_excess_open_bps'))}",
        "",
        "出場規則：與進場同一種價格（開盤→開盤、零股→零股、收盤→收盤），第 5 個交易日；",
        "出場日開盤跌停則順延。持有期間的除權息已計入。原始逐筆資料：~/twstk/paper/trades.csv",
        "",
        "## 第 5 步：當沖先賣觀察（只記錄，不交易）",
        "",
        f"- 觀察 {dt.get('days', 0)} 天、候選 {dt.get('candidates', 0)} 檔（前一日收漲停、股價 ≤ 50、近 20 日成交金額中位數 ≥ 5,000 萬）",
        f"- 有永豐「可否先賣」狀態的：{dt.get('with_status', 0)} 檔，其中可先賣 {_pct(dt.get('can_short_first_ratio'))}",
        f"- 研究 D5 實際會放空的（開盤漲幅 < 9.5%、取開盤漲幅最大 5 檔）：{dt.get('d5_signals', 0)} 檔，其中可先賣 {_pct(dt.get('d5_can_short_first_ratio'))}",
        f"- 收盤仍鎖漲停比例：{_pct(dt.get('locked_close_ratio'))}",
        "- 逐筆：~/twstk/paper/daytrade.csv",
    ]
    if len(closed):
        md += ["", "## 逐筆", "", closed[["signal_date", "stock_id", "name", "entry_date", "exit_date",
                                          "net_open_bps", "net_odd_bps", "net_close_bps",
                                          "entry_odd_spread_bps"]].to_markdown(index=False, floatfmt=".0f")]
    return "\n".join(md)


def step2_markdown(res: Dict[str, dict], verdict: Dict[str, object], meta: Dict[str, object]) -> str:
    ref = config.reference() or {}

    def row(k, label):
        r = res[k]
        rtxt = f"{ref[k]['net_bps']:+.0f} / t {ref[k]['t']}" if k in ref else "—"
        dd = r.get("max_drawdown_sum")
        return (f"| {label} | {r['trades']} | {_f(r.get('gross_bps'), '{:+.1f}')} | {_f(r['net_bps'], '{:+.1f}')} | "
                f"{_f(r.get('t_net'))} | {_f(r.get('ex_bps'), '{:+.1f}')} | {_f(r.get('t_ex'))} | "
                f"{r.get('pos_years', '—')} | {_f(dd, '{:.0%}')} | {rtxt} |")

    years = sorted(set(res["research"].get("yearly_net_bps", {})) | set(res["holdout"].get("yearly_net_bps", {})))
    yr = ["| 年 | 研究區 每筆淨利 bps | 保留區 每筆淨利 bps |", "|---|---|---|"]
    for y in years:
        a = res["research"].get("yearly_net_bps", {}).get(y)
        b = res["holdout"].get("yearly_net_bps", {}).get(y)
        yr.append(f"| {y} | {_f(a, '{:+.0f}')} | {_f(b, '{:+.0f}')} |")

    md = [
        "# F1 用官方品質資料重跑（第 2 步）",
        "",
        f"- 資料：FinMind 日線（含下市股）＋除權息/減資還原；{meta.get('first_date')} ～ {meta.get('last_date')}，"
        f"{meta.get('stocks')} 檔",
        f"- 程式：原始 core.py / ml.py / evalml.py，未改任何特徵、參數、選股規則、成本（指紋 {meta.get('code')}）",
        "",
        "| 區間 | 筆數 | 每筆毛利 bps | 每筆淨利 bps | t | 超額 bps | 超額 t | 正報酬年 | 最大回撤 | 研究線參考 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        row("research", "研究區 2017～2024-06"),
        row("holdout", "保留區 2024-07 起"),
        "",
        "## 年度",
        "",
        "\n".join(yr),
        "",
        "## 判定",
        "",
        "通過：與研究線方向一致、差距在範圍內，開始第 3 步紙上前推。" if verdict["ok"] else
        "**停止並回報**（沒有調整任何東西去對齊）：\n" + "\n".join(f"- {x}" for x in verdict["issues"]),
        "",
        "說明：t 與超額 t 用原始程式的算法（每天 5 檔平均、Newey-West 修正 5 日重疊）。",
        "最大回撤＝5 份資金輪替的報酬加總曲線，從高點的最大跌幅。",
    ]
    return "\n".join(md)
