"""Daily incremental update from the exchanges' own after-close files
(TWSE 每日收盤行情 + TPEx 上櫃股票行情): two requests per day, official data.

Corporate actions for the new day:
  * reference = close - change differs from last close  -> implied event,
  * rows the exchange marks "X"/除權息 (change not comparable) -> look the
    stock up in FinMind's event datasets (a handful of calls per day).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from . import config, corpactions, store, universe
from .finmind import FinMind

log = logging.getLogger("twstk")

TWSE_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
TPEX_URL_NEW = "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
TPEX_URL_OLD = "https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131 Safari/537.36",
      "Referer": "https://www.twse.com.tw/zh/trading/historical/mi-index.html"}
TAG = re.compile(r"<[^>]+>")


def _num(x) -> float:
    if x is None:
        return np.nan
    s = TAG.sub("", str(x)).replace(",", "").strip()
    if s in ("", "--", "---", "----", "N/A", "除權", "除息", "除權息"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _tables(j: dict) -> List[Tuple[List[str], List[list]]]:
    out = []
    for t in j.get("tables", []) or []:
        if t.get("fields") and t.get("data") is not None:
            out.append(([str(f).strip() for f in t["fields"]], t["data"]))
    for k, v in j.items():  # legacy fieldsN/dataN layout
        m = re.fullmatch(r"fields(\d+)", k)
        if m and f"data{m.group(1)}" in j:
            out.append(([str(f).strip() for f in v], j[f"data{m.group(1)}"]))
    if "aaData" in j:
        out.append(([], j["aaData"]))
    return out


def _col(fields: List[str], *names: str) -> Optional[int]:
    for n in names:
        for i, f in enumerate(fields):
            if f.replace(" ", "") == n:
                return i
    for n in names:
        for i, f in enumerate(fields):
            if n in f.replace(" ", ""):
                return i
    return None


# ---------------------------------------------------------------- TWSE
def parse_twse(j: dict, day: pd.Timestamp) -> pd.DataFrame:
    for fields, data in _tables(j):
        if _col(fields, "證券代號") is None or _col(fields, "收盤價") is None:
            continue
        ix = {k: _col(fields, *v) for k, v in {
            "code": ("證券代號",), "vol": ("成交股數",), "trades": ("成交筆數",),
            "amount": ("成交金額",), "open": ("開盤價",), "high": ("最高價",), "low": ("最低價",),
            "close": ("收盤價",), "sign": ("漲跌(+/-)",), "chg": ("漲跌價差",)}.items()}
        rows = []
        for r in data:
            sign_txt = TAG.sub("", str(r[ix["sign"]])).strip() if ix["sign"] is not None else ""
            chg = _num(r[ix["chg"]]) if ix["chg"] is not None else np.nan
            x = sign_txt.upper() == "X"
            if sign_txt == "-":
                chg = -chg
            elif sign_txt in ("", " ") and not np.isnan(chg) and chg == 0:
                chg = 0.0
            rows.append({"date": day, "stock_id": str(r[ix["code"]]).strip(),
                         "open": _num(r[ix["open"]]), "high": _num(r[ix["high"]]),
                         "low": _num(r[ix["low"]]), "close": _num(r[ix["close"]]),
                         "volume": _num(r[ix["vol"]]), "amount": _num(r[ix["amount"]]),
                         "trades": _num(r[ix["trades"]]),
                         "change": np.nan if x else chg, "x_mark": x, "source": "twse"})
        return pd.DataFrame(rows)
    return pd.DataFrame()


def fetch_twse(day: pd.Timestamp, s: requests.Session) -> Optional[pd.DataFrame]:
    r = s.get(TWSE_URL, params={"date": f"{day:%Y%m%d}", "type": "ALLBUT0999", "response": "json"},
              headers=UA, timeout=60)
    r.raise_for_status()
    j = r.json()
    if str(j.get("stat", "")).upper() != "OK":
        return None
    df = parse_twse(j, day)
    return df if len(df) else None


# ---------------------------------------------------------------- TPEx
def parse_tpex(j: dict, day: pd.Timestamp) -> pd.DataFrame:
    for fields, data in _tables(j):
        if fields and (_col(fields, "代號") is None or _col(fields, "收盤") is None):
            continue
        if fields:
            ix = {k: _col(fields, *v) for k, v in {
                "code": ("代號",), "close": ("收盤",), "chg": ("漲跌",), "open": ("開盤",),
                "high": ("最高",), "low": ("最低",), "vol": ("成交股數",), "amount": ("成交金額(元)", "成交金額"),
                "trades": ("成交筆數",), "next_ref": ("次日參考價",)}.items()}
        else:  # legacy aaData without field names
            ix = {"code": 0, "close": 2, "chg": 3, "open": 4, "high": 5, "low": 6, "vol": 8,
                  "amount": 9, "trades": 10, "next_ref": 16}
        rows = []
        for r in data:
            raw_chg = TAG.sub("", str(r[ix["chg"]])).strip() if ix["chg"] is not None else ""
            chg = _num(raw_chg)
            x = np.isnan(chg) and raw_chg not in ("", "--", "---")
            rows.append({"date": day, "stock_id": str(r[ix["code"]]).strip(),
                         "open": _num(r[ix["open"]]), "high": _num(r[ix["high"]]),
                         "low": _num(r[ix["low"]]), "close": _num(r[ix["close"]]),
                         "volume": _num(r[ix["vol"]]), "amount": _num(r[ix["amount"]]),
                         "trades": _num(r[ix["trades"]]), "change": chg, "x_mark": x,
                         "next_ref": _num(r[ix["next_ref"]]) if ix.get("next_ref") is not None and ix["next_ref"] < len(r) else np.nan,
                         "source": "tpex"})
        return pd.DataFrame(rows)
    return pd.DataFrame()


def fetch_tpex(day: pd.Timestamp, s: requests.Session) -> Optional[pd.DataFrame]:
    try:
        r = s.get(TPEX_URL_NEW, params={"date": f"{day:%Y/%m/%d}", "type": "EW", "response": "json"},
                  headers=UA, timeout=60)
        if r.status_code == 200:
            df = parse_tpex(r.json(), day)
            if len(df):
                return df
    except (requests.RequestException, ValueError) as e:
        log.info("TPEx new endpoint failed: %s", type(e).__name__)
    roc = f"{day.year - 1911}/{day:%m/%d}"
    r = s.get(TPEX_URL_OLD, params={"l": "zh-tw", "d": roc, "se": "AL", "o": "json"}, headers=UA, timeout=60)
    r.raise_for_status()
    df = parse_tpex(r.json(), day)
    return df if len(df) else None


# ---------------------------------------------------------------- ingest
def ingest(day: pd.Timestamp, fm: Optional[FinMind], s: Optional[requests.Session] = None,
           prev_closes: Optional[pd.Series] = None) -> Optional[pd.DataFrame]:
    """Fetch, filter to common stocks, save, detect events. None if not published yet."""
    s = s or requests.Session()
    day = pd.Timestamp(day).normalize()
    tw = fetch_twse(day, s)
    if tw is None:
        return None
    tp = fetch_tpex(day, s)
    if tp is None:
        return None
    raw = pd.concat([tw, tp], ignore_index=True)
    raw = raw[raw["stock_id"].map(universe.is_common_code)]
    keep = allowed_codes()
    if keep is not None:
        raw = raw[raw["stock_id"].isin(keep)]
    x_codes = raw.loc[raw["x_mark"].fillna(False).astype(bool), "stock_id"].tolist()
    daily = store.clean(raw.copy())
    store.save_daily(day, daily)
    record_events(day, daily, x_codes, fm, prev_closes)
    log.info("official %s: %d stocks (twse %d, tpex %d), X-marked %d",
             day.date(), len(daily), (daily["source"] == "twse").sum(), (daily["source"] == "tpex").sum(), len(x_codes))
    return daily


def allowed_codes() -> Optional[set]:
    p = config.STATE / "universe.parquet"
    if not p.exists():
        return None
    uni = pd.read_parquet(p)
    return set(uni.loc[uni["market"] != "delisted", "stock_id"].astype(str))


def refresh_universe(fm: FinMind) -> None:
    """Add new listings (one request); never drops delisted names."""
    p = config.STATE / "universe.parquet"
    old = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["stock_id"])
    new = universe.listed(fm)
    add = new[~new["stock_id"].isin(old["stock_id"])]
    if len(add):
        log.info("new listings: %s", ", ".join(add["stock_id"]))
    pd.concat([old, add], ignore_index=True).to_parquet(p, index=False)


def last_closes(before: pd.Timestamp, panel: Optional[pd.DataFrame] = None) -> pd.Series:
    panel = store.load_raw_panel() if panel is None else panel
    panel = panel[(panel["date"] < before) & panel["close"].notna()]
    return panel.sort_values("date").groupby("stock_id")["close"].last()


def record_events(day: pd.Timestamp, daily: pd.DataFrame, x_codes: List[str], fm: Optional[FinMind],
                  prev: Optional[pd.Series] = None) -> pd.DataFrame:
    prev = last_closes(day) if prev is None else prev
    d = daily.set_index("stock_id")
    rows = []
    for sid in d.index:
        if sid in x_codes or sid not in prev.index:
            continue
        close, chg = d.at[sid, "close"], d.at[sid, "change"]
        if np.isnan(close) or np.isnan(chg):
            continue
        ref, pc = close - chg, prev[sid]
        if ref > 0 and abs(ref / pc - 1) > 0.0005 and abs(ref - pc) > 0.011:
            rows.append({"date": day, "stock_id": sid, "kind": "official", "before": pc, "after": ref,
                         "factor": ref / pc})
    pending = []
    for sid in x_codes:
        got = pd.DataFrame(columns=corpactions.EVENT_COLS)
        if fm is not None:
            start = (day - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            for ds in ("TaiwanStockDividendResult", "TaiwanStockCapitalReductionReferencePrice"):
                e = corpactions.fetch_one(fm, ds, sid, start, f"{day:%Y-%m-%d}")
                e = e[e["date"] == day]
                if len(e):
                    got = e
                    break
        if len(got):
            rows.extend(got.to_dict("records"))
        else:
            pending.append(sid)
    ev = pd.DataFrame(rows, columns=corpactions.EVENT_COLS)
    if len(ev):
        ev.to_parquet(config.EVENT_DIR / f"official_{day:%Y%m%d}.parquet", index=False)
    if pending:
        _add_pending(day, pending)
    return ev


def _add_pending(day: pd.Timestamp, codes: List[str]) -> None:
    p = config.STATE / "pending_events.json"
    cur: Dict[str, List[str]] = json.loads(p.read_text()) if p.exists() else {}
    cur.setdefault(f"{day:%Y-%m-%d}", [])
    cur[f"{day:%Y-%m-%d}"] = sorted(set(cur[f"{day:%Y-%m-%d}"]) | set(codes))
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=1))


def retry_pending(fm: FinMind) -> List[str]:
    """Re-query FinMind for X-marked rows still unexplained. Returns codes still missing after 3 tries."""
    p = config.STATE / "pending_events.json"
    if not p.exists():
        return []
    cur = json.loads(p.read_text())
    tries_p = config.STATE / "pending_tries.json"
    tries = json.loads(tries_p.read_text()) if tries_p.exists() else {}
    unresolved, gave_up = {}, []
    for ds_day, codes in cur.items():
        day = pd.Timestamp(ds_day)
        left = []
        for sid in codes:
            found = False
            for ds in ("TaiwanStockDividendResult", "TaiwanStockCapitalReductionReferencePrice",
                       "TaiwanStockSplitPrice"):
                e = corpactions.fetch_one(fm, ds, sid, ds_day, ds_day)
                if len(e):
                    e.to_parquet(config.EVENT_DIR / f"official_{day:%Y%m%d}_{sid}.parquet", index=False)
                    found = True
                    break
            if not found:
                k = f"{ds_day}:{sid}"
                tries[k] = tries.get(k, 0) + 1
                if tries[k] >= 3:
                    gave_up.append(f"{sid}@{ds_day}")
                else:
                    left.append(sid)
        if left:
            unresolved[ds_day] = left
    p.write_text(json.dumps(unresolved, ensure_ascii=False, indent=1))
    tries_p.write_text(json.dumps(tries))
    return gave_up
