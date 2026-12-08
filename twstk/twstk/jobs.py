"""Scheduled jobs. Every job: refuses to run while ~/twstk/STOP exists,
takes a per-job lock, and logs to ~/twstk/logs/<job>.log.

  history  (hourly until done)  step 1 download, resumable
  daily    (15:30 TPE, weekdays) official update -> settle -> signals -> Telegram
  record   (08:50 TPE, weekdays) morning odd-lot recorder (simulation login)
  rerun    (manual, once)       step 2 with the original F1 code
"""
from __future__ import annotations

import fcntl
import json
import logging
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np
import pandas as pd

from . import (config, corpactions, creds, daily_official, f1_bridge, guard, history, notify, paper,
               report, sim, sj_recorder, stats, store)
from .finmind import FinMind

log = logging.getLogger("twstk")
STEP2_OK = "step2_ok.json"


@contextmanager
def job_lock(name: str):
    config.ensure_dirs()
    with open(config.STATE / f"{name}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("%s already running; exiting", name)
            yield False
            return
        yield True


def _preflight(name: str) -> bool:
    guard.setup_logging(name)
    why = guard.stopped()
    if why:
        log.warning("STOP flag present, %s not run:\n%s", name, why)
        return False
    if guard.in_quiet_window():
        log.info("08:00-08:30 TPE quiet window; %s not run", name)
        return False
    return True


def _fm() -> FinMind:
    return FinMind(creds.finmind_token())


def today() -> pd.Timestamp:
    return pd.Timestamp(guard.now_tpe().date())


def step2_ok() -> bool:
    return (config.STATE / STEP2_OK).exists()


# ----------------------------------------------------------------- step 1
def job_history() -> None:
    if not _preflight("history"):
        return
    with job_lock("history") as ok:
        if not ok:
            return
        if history.finished():
            return
        history.run(_fm())


# ----------------------------------------------------------------- step 2
def job_rerun() -> None:
    if not _preflight("rerun"):
        return
    with job_lock("rerun") as ok:
        if not ok:
            return
        if not history.finished():
            log.info("history not finished; step 2 waits")
            return
        try:
            engine = f1_bridge.F1Engine()
        except f1_bridge.F1Missing as e:
            log.error(str(e))
            notify.send(f"第 2 步無法開始：{e}")
            return
        panel = store.load_raw_panel()
        ev = corpactions.load_events()
        adj = corpactions.adjust(panel, ev)
        if hasattr(engine, "backtest"):
            trades = engine.backtest(adj)
        else:
            trades = sim.simulate(adj, engine.walk_forward_scores(adj), sim.tradable_mask(adj))
        res = {"research": stats.period_stats(trades, config.RESEARCH_START, config.RESEARCH_END),
               "holdout": stats.period_stats(trades, config.HOLDOUT_START, None)}
        yr = stats.yearly(trades)
        verdict = stats.compare_to_reference(res)
        meta = {"first_date": str(adj["date"].min().date()), "last_date": str(adj["date"].max().date()),
                "code": f1_bridge.fingerprint()}
        stamp = f"{today():%Y%m%d}"
        trades.to_csv(config.REPORTS / f"step2_trades_{stamp}.csv", index=False)
        md = report.step2_markdown(res, yr, verdict, meta)
        (config.REPORTS / f"step2_{stamp}.md").write_text(md, encoding="utf-8")
        r, h = res["research"], res["holdout"]
        ref = config.reference() or {}

        def rt(k):
            return f"（參考 {ref[k]['net_bps']:+.0f} / {ref[k]['t']}）" if k in ref else ""
        notify.send(f"第 2 步完成\n研究區：淨 {r['net_bps']:+.0f} bps，t {r['t_trade']:.2f}{rt('research')}\n"
                    f"保留區：淨 {h['net_bps']:+.0f} bps，t {h['t_trade']:.2f}{rt('holdout')}\n"
                    f"報告：~/twstk/reports/step2_{stamp}.md")
        if verdict["ok"]:
            (config.STATE / STEP2_OK).write_text(json.dumps({"date": stamp, "res": res}, default=float))
        else:
            guard.halt("第 2 步需要人工確認：" + "；".join(verdict["issues"]))


# ----------------------------------------------------------------- morning
def job_record() -> None:
    if not _preflight("record"):
        return
    with job_lock("record") as ok:
        if not ok:
            return
        day = today()
        if day.weekday() >= 5:
            return
        L = paper.load()
        codes = L.loc[L["status"].isin(["pending", "open"]), "stock_id"].astype(str).unique().tolist()
        if not codes:
            log.info("no positions to watch")
            return
        try:
            sj_recorder.record(codes, day)
        except guard.StopCondition:
            raise
        except Exception as e:  # recorder failure must not stop the daily ledger
            log.exception("recorder failed")
            notify.send(f"⚠️ 早盤零股紀錄失敗：{type(e).__name__}（今日零股價會缺）")


# ----------------------------------------------------------------- daily
def _ingest_with_wait(day: pd.Timestamp, fm: Optional[FinMind], wait: bool) -> bool:
    if store.daily_path(day).exists():
        return True
    deadline = pd.Timestamp.combine(day.date(), pd.Timestamp("18:30").time()).tz_localize(guard.TPE)
    while True:
        try:
            if daily_official.ingest(day, fm) is not None:
                return True
        except Exception as e:
            log.warning("official fetch error: %s", type(e).__name__)
        if not wait or guard.now_tpe() >= deadline:
            return False
        time.sleep(600)


def _last_settled() -> Optional[pd.Timestamp]:
    p = config.STATE / "last_settled.txt"
    return pd.Timestamp(p.read_text().strip()) if p.exists() else None


def _set_last_settled(d: pd.Timestamp) -> None:
    (config.STATE / "last_settled.txt").write_text(f"{d:%Y-%m-%d}")


def _market_fn(adj: pd.DataFrame, tdays: pd.DatetimeIndex):
    a_open = sim.wide(adj, "adj_open")
    trad = sim.tradable_mask(adj)

    def f(e: pd.Timestamp, x: pd.Timestamp) -> float:
        i = tdays.get_loc(e)
        if i == 0:
            return np.nan
        T = tdays[i - 1]
        names = trad.columns[trad.loc[T].fillna(False).astype(bool)] if T in trad.index else []
        if len(names) == 0 or e not in a_open.index or x not in a_open.index:
            return np.nan
        r = a_open.loc[x, names] / a_open.loc[e, names] - 1
        return float(r.mean())
    return f


def job_daily(day: Optional[pd.Timestamp] = None, wait: bool = True) -> None:
    if not _preflight("daily"):
        return
    with job_lock("daily") as ok:
        if not ok:
            return
        day = pd.Timestamp(day) if day is not None else today()
        if day.weekday() >= 5:
            return
        fm = _fm()
        if day.weekday() == 0 and history.finished():
            daily_official.refresh_universe(fm)
        if not _ingest_with_wait(day, fm, wait):
            log.info("%s: no official close file (holiday?)", day.date())
            return
        if not history.finished():
            log.info("history still downloading; official file for %s saved", day.date())
            return
        dailies = sorted(config.DAILY_DIR.glob("*.parquet"))
        if dailies:
            first = pd.Timestamp(dailies[0].stem)
            n = history.catch_up(fm, first - pd.Timedelta(days=1))
            if n:
                log.info("catch-up filled %d stocks up to %s", n, (first - pd.Timedelta(days=1)).date())
        gave_up = daily_official.retry_pending(fm)
        if gave_up:
            notify.send("⚠️ 這些除權息/減資事件查不到參考價，暫以不調整處理：" + "、".join(gave_up))
        if not step2_ok():
            log.info("step 2 not passed yet; paper trading not started")
            return
        _paper_day(day)


def _paper_day(day: pd.Timestamp) -> None:
    panel = store.load_raw_panel()
    ev = corpactions.load_events()
    adj = corpactions.adjust(panel, ev)
    tdays = store.trading_days(panel)
    if day not in tdays:
        log.info("%s not a trading day in data", day.date())
        return
    L = paper.load()
    before = L.copy()

    # settle every trading day since the last one settled
    last = _last_settled()
    todo = [d for d in tdays if (last is None or d > last) and d <= day]
    if last is None:
        todo = [day]
    mkt = _market_fn(adj, tdays)
    for d in todo:
        rows = panel[panel["date"] == d]
        prev = panel[(panel["date"] < d) & panel["close"].notna()].groupby("stock_id")["close"].last()
        odd = sj_recorder.summarize(config.QUOTES / f"{d:%Y%m%d}.jsonl")
        L = paper.settle_day(L, d, tdays, rows, prev, ev, odd, market_open_ret=mkt)
        _set_last_settled(d)

    # model trained to the end of last year (retrain on the first run of a new year)
    engine = f1_bridge.F1Engine()
    y = day.year - 1
    model = f1_bridge.load_model(y)
    if model is None:
        model = engine.fit(adj, pd.Timestamp(f"{y}-12-31"))
        f1_bridge.save_model(model, y, {"trained_on": f"{day:%Y-%m-%d}"})
        notify.send(f"F1 模型已重訓（資料到 {y}-12-31）")
    sc = engine.score(model, adj, day)
    sc = sc[sc["tradable"].astype(bool)].sort_values("score", ascending=False).head(config.TOP_N)
    rows = panel[panel["date"] == day].set_index("stock_id")
    uni = pd.read_parquet(config.STATE / "universe.parquet").set_index("stock_id")
    picks = pd.DataFrame({"stock_id": sc["stock_id"].astype(str).values, "score": sc["score"].values})
    picks["name"] = picks["stock_id"].map(uni["name"]).fillna("")
    picks["close"] = picks["stock_id"].map(rows["close"])
    L = paper.add_signals(L, day, picks)
    paper.save(L)
    picks.to_csv(config.PAPER / f"signals_{day:%Y%m%d}.csv", index=False)

    ds = f"{day:%Y-%m-%d}"
    events = {
        "entered": int(((L["entry_date"] == ds) & L["status"].isin(["open", "closed"])).sum()),
        "skipped": int(((L["entry_date"] == ds) & (L["status"] == "skipped")).sum()),
        "exited": int((L["exit_date"] == ds).sum()),
        "postponed": int((pd.to_numeric(L["postponed"], errors="coerce").fillna(0).sum()
                          - pd.to_numeric(before["postponed"], errors="coerce").fillna(0).sum())),
    }
    notify.send(report.daily_message(day, picks, L, events))

    flag = config.STATE / "report20_sent"
    if paper.settled_signal_days(L) >= 20 and not flag.exists():
        md = report.twenty_day_report(L)
        out = config.REPORTS / f"paper_20d_{day:%Y%m%d}.md"
        out.write_text(md, encoding="utf-8")
        flag.write_text(ds)
        s = paper.summary(L)
        notify.send("🔔 前推滿 20 個交易日\n"
                    f"開盤 {report._b(s['mean_net_open_bps'])}｜零股 {report._b(s['mean_net_odd_bps'])}｜"
                    f"收盤 {report._b(s['mean_net_close_bps'])}\n零股價差中位數 "
                    f"{report._b(s['odd_spread_median_bps']).replace('+', '')}\n報告：{out}")
