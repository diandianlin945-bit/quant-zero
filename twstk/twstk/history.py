"""Step 1: download 2014+ daily prices for every listed/OTC/delisted common stock
plus corporate-action datasets. Resumable; safe to re-run (cron does, hourly).
"""
from __future__ import annotations

import json
import logging
from datetime import timedelta

import pandas as pd

from . import config, corpactions, guard, notify, store, universe
from .finmind import FinMind

log = logging.getLogger("twstk")
PROGRESS = "history_progress.json"


def _load_progress() -> dict:
    p = config.STATE / PROGRESS
    return json.loads(p.read_text()) if p.exists() else {"done": {}, "events_bulk": {}, "finished": False}


def _save_progress(pr: dict) -> None:
    p = config.STATE / PROGRESS
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(pr, ensure_ascii=False, indent=0))
    tmp.replace(p)


def run(fm: FinMind, end: str | None = None) -> dict:
    config.ensure_dirs()
    pr = _load_progress()
    end = end or pr.get("end") or guard.now_tpe().strftime("%Y-%m-%d")
    pr["end"] = end
    start = config.HISTORY_START

    uni_path = config.STATE / "universe.parquet"
    if uni_path.exists():
        uni = pd.read_parquet(uni_path)
    else:
        uni = universe.build(fm)
        uni.to_parquet(uni_path, index=False)
        log.info("universe: %d stocks (%d delisted)", len(uni), (uni["market"] == "delisted").sum())

    # corporate-action datasets: try one bulk call each, else per stock below
    for ds in corpactions.DATASETS:
        if ds in pr["events_bulk"]:
            continue
        ev = corpactions.fetch_bulk(fm, ds, start, end)
        if ev is None:
            pr["events_bulk"][ds] = "per_stock"
        else:
            ev.to_parquet(config.EVENT_DIR / f"{ds}.parquet", index=False)
            pr["events_bulk"][ds] = "bulk"
            log.info("%s bulk: %d events", ds, len(ev))
        _save_progress(pr)

    per_stock_ds = [ds for ds, how in pr["events_bulk"].items() if how == "per_stock"]
    total = len(uni)
    for i, row in enumerate(uni.itertuples(index=False), 1):
        sid = row.stock_id
        done = pr["done"].setdefault(sid, [])
        if "price" not in done:
            df = store.normalize_finmind_price(
                fm.get("TaiwanStockPrice", data_id=sid, start_date=start, end_date=end))
            store.save_price(sid, df)
            done.append("price")
        for ds in per_stock_ds:
            if ds in done:
                continue
            ev = corpactions.fetch_one(fm, ds, sid, start, end)
            if not ev.empty:
                ev.to_parquet(config.EVENT_DIR / f"{ds}__{sid}.parquet", index=False)
            done.append(ds)
        _save_progress(pr)
        if i % 50 == 0:
            log.info("history %d/%d (%s)", i, total, sid)

    if not pr.get("finished"):
        pr["finished"] = True
        _save_progress(pr)
        summary = qa_summary()
        log.info("history finished: %s", summary)
        notify.send("第 1 步：歷史資料下載完成\n" + "\n".join(f"{k}: {v}" for k, v in summary.items()))
    return pr


def finished() -> bool:
    return bool(_load_progress().get("finished"))


def qa_summary() -> dict:
    panel = store.load_raw_panel()
    ev = corpactions.load_events()
    implied = corpactions.detect_from_change(panel)
    cmp_ = corpactions.compare_sources(ev, implied)
    adj = corpactions.adjust(panel, ev)
    jumps = corpactions.qa_jumps(adj)
    jumps.to_csv(config.REPORTS / "qa_jumps.csv", index=False)
    cmp_["implied_without_dataset_rows"].to_csv(config.REPORTS / "qa_implied_unmatched.csv", index=False)
    uni = pd.read_parquet(config.STATE / "universe.parquet")
    have = set(panel["stock_id"].unique())
    return {
        "stocks_in_universe": len(uni),
        "stocks_with_prices": len(have),
        "delisted_with_prices": int(uni[uni["market"] == "delisted"]["stock_id"].isin(have).sum()),
        "rows": len(panel),
        "first_date": str(panel["date"].min().date()) if len(panel) else None,
        "last_date": str(panel["date"].max().date()) if len(panel) else None,
        "events": len(ev),
        "implied_events_unmatched": cmp_["implied_without_dataset"],
        "suspicious_jumps": len(jumps),
    }


def catch_up(fm: FinMind, last_needed: pd.Timestamp) -> int:
    """Bridge the gap between the history end date and the first official
    daily file (per stock, only if a gap exists). Returns stocks updated."""
    pr = _load_progress()
    hist_end = pd.Timestamp(pr.get("end"))
    if hist_end >= last_needed:
        return 0
    start = (hist_end + timedelta(days=1)).strftime("%Y-%m-%d")
    uni = pd.read_parquet(config.STATE / "universe.parquet")
    alive = uni[uni["market"] != "delisted"]
    n = 0
    for sid in alive["stock_id"]:
        new = store.normalize_finmind_price(
            fm.get("TaiwanStockPrice", data_id=sid, start_date=start, end_date=last_needed.strftime("%Y-%m-%d")))
        if new.empty:
            continue
        p = store.price_path(sid)
        old = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=store.COLS)
        store.save_price(sid, store.clean(pd.concat([old, new], ignore_index=True)))
        n += 1
    pr["end"] = last_needed.strftime("%Y-%m-%d")
    _save_progress(pr)
    return n
