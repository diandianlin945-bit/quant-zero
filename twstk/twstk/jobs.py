"""Scheduled jobs. Every job refuses to run while ~/twstk/STOP exists or during
08:00-08:30 TPE, takes a per-job lock, and logs to ~/twstk/logs/<job>.log.

  hourly   step 1 download -> step 4 revenue download -> (once) step 2 -> (once) step 4 tests
  record   08:50 TPE weekdays: Sinopac simulation login, every stock's sell-first
           status (step 5) + odd-lot/regular quotes for open paper positions (step 3)
  daily    15:30 TPE weekdays: official close files -> step 5 candidates ->
           paper ledger settle -> tomorrow's 5 names -> Telegram
Heavy computations (steps 2/4, yearly model) run niced, only outside the
Taiwan stock session, and only with enough free memory, so the live systems
on the VPS are never starved.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np
import pandas as pd

from . import (config, corpactions, creds, daily_official, daytrade, f1_bridge, guard, history, notify,
               paper, report, revenue, sj_recorder, stats, store)
from .finmind import FinMind

log = logging.getLogger("twstk")
STEP2_OK = "step2_ok.json"
STEP2_DONE = "step2_done.json"
STEP4_DONE = "step4_done.json"
HEAVY_GB_PER_MCELL = 0.75      # measured: ~0.75 GB per million (date x stock) cells, float64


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


# ----------------------------------------------------------------- resources
def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def heavy_window_open() -> bool:
    """Heavy work only outside 07:30-14:30 TPE (stock session and the hour around it)."""
    t = guard.now_tpe().time()
    return not (pd.Timestamp("07:30").time() <= t < pd.Timestamp("14:30").time())


def _full_core():
    """Whole-history core (heavy). Chooses float32 if memory is tight; halts if still not enough."""
    try:
        os.nice(15)
    except OSError:
        pass
    raw = store.load_raw_panel()
    ev = corpactions.load_events()
    cells = raw["date"].nunique() * raw["stock_id"].nunique() / 1e6
    need64 = cells * HEAVY_GB_PER_MCELL
    avail = mem_available_gb()
    dtype = np.float64
    if np.isfinite(avail) and avail < need64 * 1.3:
        dtype = np.float32
        if avail < need64 * 0.6:
            guard.halt(f"VPS 可用記憶體 {avail:.1f} GB，完整回測約需 {need64*0.55:.1f}～{need64:.1f} GB；"
                       "為避免影響 quant9，不在 VPS 上硬跑")
    log.info("full core: %.1fM cells, %s, mem available %.1f GB", cells, np.dtype(dtype).name, avail)
    P = f1_bridge.build_P(raw, ev, dtype)
    del raw
    core = f1_bridge.load_core(P)
    feats, names = f1_bridge.compute_features(core)
    return core, feats, names


def _recent_core(day: pd.Timestamp):
    """~400 trading days: enough for every F1 window (<=250) — same values at `day`."""
    raw = store.load_raw_panel(since=day - pd.Timedelta(days=620))
    ev = corpactions.load_events()
    P = f1_bridge.build_P(raw, ev)
    core = f1_bridge.load_core(P)
    feats, names = f1_bridge.compute_features(core)
    return raw, ev, core, feats, names


# ----------------------------------------------------------------- hourly chain
def job_hourly() -> None:
    if not _preflight("hourly"):
        return
    with job_lock("hourly") as ok:
        if not ok:
            return
        fm = None
        if not history.finished():
            fm = fm or _fm()
            history.run(fm)
        if history.finished() and not revenue.finished():
            fm = fm or _fm()
            revenue.run(fm)
        if not heavy_window_open():
            return
        if history.finished() and not (config.STATE / STEP2_DONE).exists():
            run_step2()
        if revenue.finished() and (config.STATE / STEP2_DONE).exists() and not (config.STATE / STEP4_DONE).exists():
            run_step4()
        # new year: train the "to last year end" paper model ahead of the first 15:30 run
        if step2_ok() and not f1_bridge.model_path(today().year - 1).exists():
            _paper_model(today().year)


# ----------------------------------------------------------------- step 2
def run_step2() -> None:
    try:
        f1_bridge.check_rules()
    except (f1_bridge.F1Missing, f1_bridge.F1Mismatch) as e:
        guard.halt(f"第 2 步無法開始：{e}")
    core, feats, names = _full_core()
    last = core.adj.index[-1]
    PR, models = f1_bridge.walk_forward(core, feats, names, years=range(2017, last.year + 1), keep_models=True)
    PR.astype("float32").to_parquet(config.REPORTS / "f1_pred_h5.parquet")
    # the walk-forward model for this year IS the paper model (trained to last year end)
    if last.year in models:
        f1_bridge.save_model(models[last.year], last.year - 1, {"source": "step2 walk-forward"})
    res = {"research": f1_bridge.evaluate(core, PR, *f1_bridge.RESEARCH),
           "holdout": f1_bridge.evaluate(core, PR, f1_bridge.HOLDOUT_START, None)}
    pd.DataFrame({"ex": res["research"]["_daily_excess"], "port": res["research"]["_daily_port"]}).to_parquet(
        config.REPORTS / "f1_daily_research.parquet")
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
    verdict = stats.compare_to_reference(clean)
    meta = {"first_date": str(core.adj.index[0].date()), "last_date": str(last.date()),
            "stocks": int(core.adj.shape[1]), "code": f1_bridge.fingerprint()}
    stamp = f"{today():%Y%m%d}"
    (config.REPORTS / f"step2_{stamp}.md").write_text(report.step2_markdown(clean, verdict, meta), encoding="utf-8")
    (config.STATE / STEP2_DONE).write_text(json.dumps({"date": stamp, "res": clean, "verdict": verdict}, default=str))
    r, h = clean["research"], clean["holdout"]
    ref = config.reference() or {}

    def rt(k):
        return f"（參考 {ref[k]['net_bps']:+.0f} / t {ref[k]['t']}）" if k in ref else ""
    notify.send(f"第 2 步完成（官方品質資料重跑 F1）\n"
                f"研究區：每筆淨 {r['net_bps']:+.0f} bps，t {r['t_net']}，超額 t {r.get('t_ex')}{rt('research')}\n"
                f"保留區：每筆淨 {h['net_bps']:+.0f} bps，t {h['t_net']}，超額 t {h.get('t_ex')}{rt('holdout')}\n"
                f"判定：{'通過，開始紙上前推' if verdict['ok'] else '停下等人看'}\n報告：~/twstk/reports/step2_{stamp}.md")
    if verdict["ok"]:
        (config.STATE / STEP2_OK).write_text(json.dumps({"date": stamp}))
    else:
        guard.halt("第 2 步需要人工確認：" + "；".join(verdict["issues"]))


# ----------------------------------------------------------------- step 4
def run_step4() -> None:
    core, _, _ = _full_core()
    f = config.REPORTS / "f1_daily_research.parquet"
    f1 = pd.read_parquet(f) if f.exists() else None
    out = revenue.run_tests(core, None if f1 is None else f1["ex"].dropna(), None if f1 is None else f1["port"].dropna())
    stamp = f"{today():%Y%m%d}"
    (config.REPORTS / f"step4_{stamp}.md").write_text(revenue.markdown(out), encoding="utf-8")
    (config.STATE / STEP4_DONE).write_text(json.dumps({"date": stamp, **out}, default=str))
    lines = [f"{k}：淨 {r['net_bps']:+.0f} bps，超額 t {r.get('t_ex')}，正年 {r['pos_years']} → {'過關' if r['pass'] else '沒過'}"
             for k, r in out["results"].items()]
    cs = "、".join(f"{k} {v.get('corr')}" for k, v in out["corr_with_f1"].items()) or "—"
    notify.send("第 4 步完成（月營收，只跑研究區，保留區未開）\n" + "\n".join(lines) +
                f"\n與 F1 月超額相關係數：{cs}\n報告：~/twstk/reports/step4_{stamp}.md")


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
        try:
            sj_recorder.record(codes, day)
        except guard.StopCondition:
            raise
        except Exception as e:  # a recorder failure must not stop the ledger
            log.exception("recorder failed")
            notify.send(f"⚠️ 早盤紀錄失敗：{type(e).__name__}（今日零股價／可先賣名單會缺）")


# ----------------------------------------------------------------- daily
def _ingest_with_wait(day: pd.Timestamp, fm: Optional[FinMind], wait: bool) -> bool:
    if store.daily_path(day).exists():
        return True
    deadline = pd.Timestamp.combine(day.date(), pd.Timestamp("18:30").time()).tz_localize(guard.TPE)
    while True:
        try:
            if daily_official.ingest(day, fm) is not None:
                return True
        except guard.StopCondition:
            raise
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


def _market_fn(core):
    """Equal-weight adjusted open(E)->open(X) of everything tradable on T (core.elig)."""
    tdays = core.adj.index

    def f(e: pd.Timestamp, x: pd.Timestamp) -> float:
        if e not in tdays or x not in tdays:
            return np.nan
        i = tdays.get_loc(e)
        if i == 0:
            return np.nan
        T = tdays[i - 1]
        names = core.elig.columns[core.elig.loc[T].fillna(False).astype(bool)]
        if len(names) == 0:
            return np.nan
        return float((core.ao.loc[x, names] / core.ao.loc[e, names] - 1).mean())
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
                log.info("catch-up filled %d stocks", n)
        gave_up = daily_official.retry_pending(fm)
        if gave_up:
            notify.send("⚠️ 這些除權息/減資事件查不到參考價，暫以不調整處理：" + "、".join(gave_up))
        raw, ev, core, feats, names = _recent_core(day)
        if day not in core.adj.index:
            log.info("%s not a trading day in data", day.date())
            return
        day_rows = raw[raw["date"] == day]
        try:
            daytrade.record_day(core, day_rows, day)
        except Exception:
            log.exception("step 5 record failed")
        if not step2_ok():
            log.info("step 2 not passed yet; paper trading not started")
            return
        _paper_day(day, raw, ev, core, feats, names)


def _paper_model(year: int):
    """Model trained to the end of last year; trained here once a year if missing."""
    model = f1_bridge.load_model(year - 1)
    if model is not None:
        return model
    if not heavy_window_open():
        guard.halt("需要重訓年度模型但目前在盤中時段，等收盤後再跑")
    core, feats, names = _full_core()
    model, meta = f1_bridge.fit_year(core, feats, names, year)
    f1_bridge.save_model(model, year - 1, meta)
    notify.send(f"F1 年度模型已重訓（資料到 {meta['last_train_date']}，{meta['train_rows']} 筆）")
    return model


def _paper_day(day, raw, ev, core, feats, names) -> None:
    tdays = core.adj.index
    L = paper.load()
    before = L.copy()
    last = _last_settled()
    todo = [d for d in tdays if (last is None or d > last) and d <= day] if last is not None else [day]
    mkt = _market_fn(core)
    for d in todo:
        rows = raw[raw["date"] == d]
        prev = raw[(raw["date"] < d) & raw["close"].notna()].groupby("stock_id")["close"].last()
        odd = sj_recorder.summarize(config.QUOTES / f"{d:%Y%m%d}.jsonl")
        L = paper.settle_day(L, d, tdays, rows, prev, ev, odd, market_open_ret=mkt)
        _set_last_settled(d)

    model = _paper_model(day.year)
    sc = f1_bridge.score(core, feats, names, model, day)
    top = sc[sc["top"]].sort_values("score", ascending=False)
    rows = raw[raw["date"] == day].set_index("stock_id")
    uni = pd.read_parquet(config.STATE / "universe.parquet").set_index("stock_id")
    picks = pd.DataFrame({"stock_id": top["stock_id"].astype(str).values, "score": top["score"].values})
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
        "postponed": int(pd.to_numeric(L["postponed"], errors="coerce").fillna(0).sum()
                         - pd.to_numeric(before["postponed"], errors="coerce").fillna(0).sum()),
    }
    notify.send(report.daily_message(day, picks, L, events, daytrade.summary()))

    for n_days in (20, 60):
        flag = config.STATE / f"report{n_days}_sent"
        if paper.settled_signal_days(L) >= n_days and not flag.exists():
            md = report.milestone_report(L, daytrade.summary(), n_days)
            out = config.REPORTS / f"paper_{n_days}d_{day:%Y%m%d}.md"
            out.write_text(md, encoding="utf-8")
            flag.write_text(ds)
            s = paper.summary(L)
            dt_ = daytrade.summary()
            notify.send(f"🔔 紙上前推滿 {n_days} 個交易日{'（期中檢查）' if n_days == 20 else '（真錢門檻）'}\n"
                        f"開盤 {report._b(s['mean_net_open_bps'])}｜零股 {report._b(s['mean_net_odd_bps'])}｜"
                        f"收盤 {report._b(s['mean_net_close_bps'])}\n零股價差中位數 "
                        f"{report._b(s['odd_spread_median_bps']).replace('+', '')}｜可先賣比例 "
                        f"{report._pct(dt_.get('d5_can_short_first_ratio'))}\n報告：{out}")
