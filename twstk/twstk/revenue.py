"""Step 4: monthly revenue (FinMind TaiwanStockMonthRevenue, 2013-01+) and the
Round-1 pre-registered tests G1 / G1b / G1c — research period only.

Spec (第1輪 事前登記規格, sections 1, 2, 4; not changed here):
  * Known at the close of the first trading day on/after the 11th of the
    following month; enter at the next open (core.fwd does open t+1).
  * G1 : surprise = (YoY_m - mean(YoY of the previous 12 months)) /
         std(YoY of the previous 12 months); top 5 among tradable; hold 20 days.
  * G1b: same, top 20.
  * G1c: revenue at a 36-month high and YoY > 20%; top 5 by YoY; hold 20 days.
  * Pass: excess (vs equal-weight tradable) t >= 2.5, net > 0 after 0.67%,
    >= 60% of years positive. Holdout is NOT opened.
Tradable range, fwd(20), open-gap skip, evaluate(): core.py, unchanged.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import config, guard, notify
from .finmind import FinMind

log = logging.getLogger("twstk")
START = "2013-01-01"
HOLD = 20
CS = 0.0067
RESEARCH_START, RESEARCH_END = "2015-01-01", "2024-06-30"   # 第0輪規格研究區（G 系列未訓練模型，不需 2017 起）
PROGRESS = "revenue_progress.json"


def rev_dir():
    d = config.DATA / "revenue"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------- download
def _progress() -> dict:
    p = config.STATE / PROGRESS
    return json.loads(p.read_text()) if p.exists() else {"done": [], "finished": False}


def finished() -> bool:
    return bool(_progress().get("finished"))


def run(fm: FinMind) -> None:
    pr = _progress()
    if pr.get("finished"):
        return
    uni = pd.read_parquet(config.STATE / "universe.parquet")
    done = set(pr["done"])
    end = guard.now_tpe().strftime("%Y-%m-%d")
    for i, sid in enumerate(uni["stock_id"].astype(str), 1):
        if sid in done:
            continue
        df = fm.get("TaiwanStockMonthRevenue", data_id=sid, start_date=START, end_date=end)
        if len(df):
            df.to_parquet(rev_dir() / f"{sid}.parquet", index=False)
        done.add(sid)
        pr["done"] = sorted(done)
        (config.STATE / PROGRESS).write_text(json.dumps(pr))
        if i % 100 == 0:
            log.info("revenue %d/%d", i, len(uni))
    pr["finished"] = True
    (config.STATE / PROGRESS).write_text(json.dumps(pr))
    n = len(list(rev_dir().glob("*.parquet")))
    notify.send(f"第 4 步：月營收下載完成（{n} 檔有資料）")


def load() -> pd.DataFrame:
    parts = [pd.read_parquet(f) for f in sorted(rev_dir().glob("*.parquet"))]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["stock_id", "period", "revenue"])
    d = pd.concat(parts, ignore_index=True)
    if "revenue_year" in d and "revenue_month" in d:
        period = pd.to_datetime(dict(year=d["revenue_year"].astype(int), month=d["revenue_month"].astype(int), day=1))
    else:  # FinMind 'date' is the month after the revenue month
        period = pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp() - pd.offsets.MonthBegin(1)
    out = pd.DataFrame({"stock_id": d["stock_id"].astype(str), "period": period,
                        "revenue": pd.to_numeric(d["revenue"], errors="coerce")})
    return out.dropna().drop_duplicates(["stock_id", "period"], keep="last")


# ----------------------------------------------------------------- signals
def monthly(rev: pd.DataFrame) -> pd.DataFrame:
    w = rev.pivot(index="period", columns="stock_id", values="revenue").sort_index()
    full = pd.date_range(w.index.min(), w.index.max(), freq="MS")
    return w.reindex(full)


def scores(rev_w: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    prev = rev_w.shift(12)
    yoy = (rev_w / prev.where(prev > 0)) - 1
    past = yoy.shift(1).rolling(12, min_periods=12)
    surprise = (yoy - past.mean()) / past.std()
    high36 = rev_w >= rev_w.rolling(36, min_periods=36).max()
    return {"surprise": surprise, "yoy": yoy, "g1c": yoy.where(high36 & (yoy > 0.20))}


def signal_date(period: pd.Timestamp, tdays: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    known = (period + pd.offsets.MonthBegin(1)) + pd.Timedelta(days=10)    # the 11th of the next month
    i = tdays.searchsorted(known)
    return tdays[i] if i < len(tdays) else None


def to_daily(monthly_score: pd.DataFrame, tdays: pd.DatetimeIndex, columns) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=tdays, columns=columns)
    for period, row in monthly_score.iterrows():
        s = signal_date(period, tdays)
        if s is None:
            continue
        r = row.reindex(columns)
        out.loc[s] = r.values
    return out


# ----------------------------------------------------------------- tests
def _pos_ratio(txt: str) -> float:
    a, b = txt.split("/")
    return int(a) / int(b) if int(b) else 0.0


def _t_simple(x: pd.Series) -> Optional[float]:
    x = pd.Series(x).dropna()
    if len(x) < 30 or x.std(ddof=1) == 0:
        return None
    return round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2)


def _combo(f1_port: pd.Series, g_port: pd.Series) -> dict:
    """Spec section 4: F1 and a passing test, half each. Monthly sums of each
    sleeve's booked returns over the overlapping research months."""
    a = f1_port.groupby(f1_port.index.to_period("M")).sum()
    b = g_port.groupby(g_port.index.to_period("M")).sum()
    j = pd.concat([a.rename("f1"), b.rename("g")], axis=1).dropna()
    if len(j) < 12:
        return {"months": int(len(j))}
    out = {"months": int(len(j))}
    for k, r in {"F1": j["f1"], "G": j["g"], "half_half": 0.5 * j["f1"] + 0.5 * j["g"]}.items():
        eq = r.cumsum()
        yr = r.groupby(r.index.year).sum()
        out[k] = {"ann_pct": round(float(r.mean() * 12 * 100), 1),
                  "max_drawdown_pct": round(float((eq - eq.cummax()).min() * 100), 1),
                  "worst_year": f"{int(yr.idxmin())} {yr.min() * 100:+.1f}%"}
    return out


def run_tests(core, f1_daily_excess: Optional[pd.Series] = None,
              f1_daily_port: Optional[pd.Series] = None) -> dict:
    rev = load()
    w = monthly(rev)
    sc = scores(w)
    tdays = core.adj.index
    cols = core.adj.columns
    F = core.fwd(HOLD)
    B = F.where(core.elig).mean(axis=1)
    defs = {"G1": ("surprise", 5), "G1b": ("surprise", 20), "G1c": ("g1c", 5)}
    s0, e0 = core.R_START, core.R_END
    core.R_START, core.R_END = pd.Timestamp(RESEARCH_START), pd.Timestamp(RESEARCH_END)
    results, monthly_ex, port = {}, {}, {}
    try:
        for name, (key, n) in defs.items():
            S = to_daily(sc[key], tdays, cols)
            sel = core.topn(S, core.elig & S.notna(), n=n) & (core.gap1 < 0.095)
            r = core.evaluate(name, sel, F, HOLD, CS, B)
            t_ex = r.get("t_ex", np.nan)
            r["pass"] = bool(t_ex is not None and np.isfinite(t_ex) and t_ex >= 2.5 and r["net_bps"] > 0
                             and _pos_ratio(r["pos_years"]) >= 0.6)
            idx = (sel.index >= core.R_START) & (sel.index <= core.R_END)
            pick = F.where(sel)[idx]
            k = pick.notna().sum(axis=1)
            net = pick.mean(axis=1) - CS
            ex = (net - B[idx]).dropna()
            r["t_ex_simple"] = _t_simple(ex)
            r["signals"] = int((k > 0).sum())
            monthly_ex[name] = ex.groupby(ex.index.to_period("M")).mean()
            port[name] = (net.where(k > 0) * (k.clip(upper=n) / n)).dropna()   # whole capital per monthly cohort
            r["yearly_net_bps"] = {int(y): round(float(v) * 1e4, 1)
                                   for y, v in net.dropna().groupby(net.dropna().index.year).mean().items()}
            results[name] = r
    finally:
        core.R_START, core.R_END = s0, e0
    corr = {}
    if f1_daily_excess is not None and len(f1_daily_excess):
        f1m = f1_daily_excess.groupby(f1_daily_excess.index.to_period("M")).mean()
        for name, g in monthly_ex.items():
            j = pd.concat([f1m.rename("f1"), g.rename("g")], axis=1).dropna()
            corr[name] = {"corr": round(float(j["f1"].corr(j["g"])), 3) if len(j) > 3 else None, "months": int(len(j))}
    combos = {}
    if f1_daily_port is not None and len(f1_daily_port):
        for name, r in results.items():
            if r["pass"]:
                c = _combo(f1_daily_port, port[name])
                cc = corr.get(name, {}).get("corr")
                c["included"] = bool(cc is not None and cc < 0.5)
                combos[name] = c
    return {"results": results, "corr_with_f1": corr, "combos": combos,
            "coverage": {"stocks_with_revenue": int(w.notna().any().sum()),
                         "first_period": str(w.index.min().date()) if len(w) else None,
                         "last_period": str(w.index.max().date()) if len(w) else None}}


def markdown(out: dict) -> str:
    md = ["# 第 4 步：月營收檢定 G1／G1b／G1c（第 1 輪登記規格，只跑研究區）", "",
          f"- 月營收：FinMind TaiwanStockMonthRevenue，{out['coverage']['first_period']} ～ "
          f"{out['coverage']['last_period']}，{out['coverage']['stocks_with_revenue']} 檔",
          "- 公布時間：次月 11 日（含）之後第一個交易日收盤才知道，隔日開盤進場；抱 20 個交易日；開盤漲幅 ≥ 9.5% 跳過；出場日開盤跌停順延",
          f"- 研究區 {RESEARCH_START} ～ {RESEARCH_END}；**保留區未開**。成本來回 0.67%。", "",
          "| 檢定 | 進場月數 | 筆數 | 每筆淨利 bps | 淨利 t | 超額 bps | 超額 t | 超額 t（不重疊簡單 t，參考） | 正報酬年數 | 判定 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in out["results"].items():
        md.append(f"| {k} | {r.get('signals')} | {r['trades']} | {r['net_bps']:+.1f} | {r['t_net']} | "
                  f"{r.get('ex_bps', float('nan')):+.1f} | {r.get('t_ex')} | {r.get('t_ex_simple')} | "
                  f"{r['pos_years']} | {'過關' if r['pass'] else '沒過'} |")
    md += ["", "判定標準（登記）：超額 t ≥ 2.5、淨利 > 0、≥ 60% 年份為正。判定用原始程式的 t（Newey-West 落後 19 期）；",
           "每月只進場一次、彼此不重疊，所以另附簡單 t 供參考，不用來判定。", "", "## 年度淨利（bps／筆）", ""]
    for k, r in out["results"].items():
        md.append(f"- {k}：" + "、".join(f"{y} {v:+.0f}" for y, v in r["yearly_net_bps"].items()))
    md += ["", "## 與 F1 的月超額報酬相關係數（研究區重疊月份）", ""]
    if out["corr_with_f1"]:
        for k, c in out["corr_with_f1"].items():
            md.append(f"- {k}：{c['corr']}（{c['months']} 個月）")
    else:
        md.append("- 尚無 F1 第 2 步結果，未計算")
    md += ["", "## 組合試算（F1 與過關者各半）", ""]
    if out.get("combos"):
        for k, c in out["combos"].items():
            if "half_half" not in c:
                md.append(f"- {k}：重疊月份只有 {c['months']} 個，不足以試算")
                continue
            md += [f"### F1 ＋ {k}（{c['months']} 個月；{'符合納入條件：相關 < 0.5' if c['included'] else '相關 ≥ 0.5，不符納入條件'}）", "",
                   "| | 年化 | 最大回撤（報酬加總） | 最差年 |", "|---|---|---|---|"]
            for lab, kk in (("F1 單獨", "F1"), (f"{k} 單獨", "G"), ("各半", "half_half")):
                x = c[kk]
                md.append(f"| {lab} | {x['ann_pct']:+.1f}% | {x['max_drawdown_pct']:.1f}% | {x['worst_year']} |")
            md.append("")
    else:
        md.append("- 沒有過關者，依規格只報相關係數，不做組合。")
    md += ["", "F1 的月報酬＝5 份資金輪替的報酬加總；月營收策略每月一批、全部資金。"]
    return "\n".join(md)
