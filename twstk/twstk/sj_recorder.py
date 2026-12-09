"""Morning recorder (Sinopac Shioaji, SIMULATION login, quotes only).

Records regular-session ticks and intraday odd-lot ticks + best bid/ask for
today's entry/exit names from 08:55 until 09:25 Taiwan time, into
~/twstk/paper/quotes/YYYYMMDD.jsonl. `summarize()` turns that into:
  reg_open, odd_price/odd_time (first real odd-lot match, normally 09:10),
  odd_bid/odd_ask/odd_spread_bps (first odd-lot book after that match),
  odd_pre_spread_bps (last odd-lot book before the first match).

This module never places, changes or cancels orders and never activates a CA
certificate. Order entry points on the client object are replaced with a
function that raises, as a second line of defence.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from typing import Iterable, List

import numpy as np
import pandas as pd

from . import config, creds, guard

log = logging.getLogger("twstk")
ORDER_METHODS = ("place_order", "update_order", "cancel_order", "place_comboorder",
                 "cancel_comboorder", "activate_ca", "reserve_stock", "reserve_earmarking")


def _refuse(*_a, **_k):
    raise RuntimeError("twstk 禁止下單 / 啟用憑證（紙上前推階段）")


def _disable_orders(api) -> None:
    for m in ORDER_METHODS:
        try:
            setattr(api, m, _refuse)
        except (AttributeError, TypeError):
            pass


def _sub(api, contract, qtype, odd: bool, unsubscribe: bool = False) -> None:
    import shioaji as sj
    fn_name = "unsubscribe" if unsubscribe else "subscribe"
    target = api if hasattr(api, fn_name) else api.quote          # 1.x new API vs older api.quote
    kwargs = {"quote_type": qtype, "intraday_odd": odd}
    try:
        kwargs["version"] = sj.QuoteVersion.v1
    except AttributeError:
        from shioaji.constant import QuoteVersion  # older releases
        kwargs["version"] = QuoteVersion.v1
    getattr(target, fn_name)(contract, **kwargs)


def _set_callbacks(api, on_tick, on_bidask) -> None:
    for owner in (api, getattr(api, "quote", None)):
        if owner is not None and hasattr(owner, "set_on_tick_stk_v1_callback"):
            owner.set_on_tick_stk_v1_callback(on_tick)
            owner.set_on_bidask_stk_v1_callback(on_bidask)
            return
    raise RuntimeError("shioaji callback API not found")


def _check_usage(api) -> None:
    try:
        u = api.usage()
        limit, remaining = float(u.limit_bytes), float(u.remaining_bytes)
    except Exception as e:  # usage endpoint missing on old versions: not a stop condition
        log.info("shioaji usage() unavailable: %s", type(e).__name__)
        return
    if limit > 0 and remaining / limit < config.SJ_MIN_REMAINING_FRACTION:
        guard.halt(f"永豐 API 流量剩餘 {remaining/limit:.0%}，低於 {config.SJ_MIN_REMAINING_FRACTION:.0%}")


def record(codes: Iterable[str], day: pd.Timestamp, until: str = config.RECORD_UNTIL) -> str:
    if config.SJ_MODE != "simulation":
        guard.halt("SJ_MODE 不是 simulation；正式環境登入需先經使用者同意")
    codes = sorted(set(str(c) for c in codes))
    out_path = config.QUOTES / f"{pd.Timestamp(day):%Y%m%d}.jsonl"
    api_key, secret = creds.sinopac_keys()
    if not (api_key and secret):
        guard.halt("找不到永豐金鑰（~/.sj.env），不在聊天中索取金鑰")
    import shioaji as sj

    api = sj.Shioaji(simulation=True)
    _disable_orders(api)
    try:
        api.login(api_key=api_key, secret_key=secret, subscribe_trade=False)
    except TypeError:
        api.login(api_key=api_key, secret_key=secret)
    _check_usage(api)
    try:
        if hasattr(api, "fetch_contracts"):
            try:
                api.fetch_contracts(contract_download=True)
            except TypeError:
                api.fetch_contracts()
    except Exception as e:
        log.info("fetch_contracts: %s", type(e).__name__)

    # step 5: every stock's day-trade (sell-first) status, before the open
    try:
        from . import daytrade
        daytrade.dump_contracts(api, day)
    except Exception as e:
        log.warning("contract dump failed: %s", type(e).__name__)
    if not codes:
        log.info("recorder: no positions to watch today")
        try:
            api.logout()
        except Exception:
            pass
        return str(out_path)

    config.QUOTES.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(out_path, "a", encoding="utf-8")

    def write(rec: dict) -> None:
        rec["rx"] = datetime.now(guard.TPE).isoformat()
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()

    def on_tick(exchange, t):
        write({"k": "tick", "code": t.code, "odd": bool(getattr(t, "intraday_odd", False)),
               "dt": str(t.datetime), "close": str(t.close), "volume": int(t.volume),
               "sim": bool(getattr(t, "simtrade", False))})

    def on_bidask(exchange, b):
        write({"k": "bidask", "code": b.code, "odd": bool(getattr(b, "intraday_odd", False)),
               "dt": str(b.datetime), "bid": [str(x) for x in b.bid_price[:5]],
               "ask": [str(x) for x in b.ask_price[:5]], "bidv": list(b.bid_volume[:5]),
               "askv": list(b.ask_volume[:5]), "sim": bool(getattr(b, "simtrade", False))})

    _set_callbacks(api, on_tick, on_bidask)
    contracts = []
    for c in codes:
        try:
            contracts.append(api.Contracts.Stocks[c])
        except Exception:
            log.warning("recorder: no contract for %s", c)
    for ct in contracts:
        for odd in (False, True):
            _sub(api, ct, sj.QuoteType.Tick, odd)
            _sub(api, ct, sj.QuoteType.BidAsk, odd)
    log.info("recorder: watching %s", ",".join(codes))

    h, m = (int(x) for x in until.split(":"))
    while True:
        now = guard.now_tpe()
        if (now.hour, now.minute) >= (h, m):
            break
        time.sleep(5)

    try:
        snaps = api.snapshots(contracts)
        for s in snaps:
            write({"k": "snapshot", "code": s.code, "ts": int(s.ts), "open": float(s.open),
                   "close": float(s.close), "high": float(s.high), "low": float(s.low)})
    except Exception as e:
        log.info("snapshots failed: %s", type(e).__name__)
    for ct in contracts:
        for odd in (False, True):
            for q in (sj.QuoteType.Tick, sj.QuoteType.BidAsk):
                try:
                    _sub(api, ct, q, odd, unsubscribe=True)
                except Exception:
                    pass
    try:
        api.logout()
    except Exception:
        pass
    fh.close()
    return str(out_path)


# ------------------------------------------------------------------ parsing
def _to_float(x) -> float:
    try:
        v = float(x)
        return v if v > 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def summarize(path) -> pd.DataFrame:
    """Per stock: reg_open, odd_price, odd_time, odd_bid, odd_ask, odd_spread_bps, odd_pre_spread_bps."""
    recs: List[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return pd.DataFrame()
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    if "sim" in df:
        df = df[~df["sim"].fillna(False).astype(bool)]
    df["t"] = pd.to_datetime(df["dt"], errors="coerce", format="ISO8601")
    df = df[df["t"].notna()]
    if df.empty:
        return pd.DataFrame()
    out = {}
    for code, g in df.groupby("code"):
        g = g.sort_values("t")
        r = {"stock_id": str(code)}
        reg = g[(g["k"] == "tick") & (~g["odd"].astype(bool))]
        reg = reg[reg["t"].dt.time >= datetime.strptime("09:00", "%H:%M").time()]
        r["reg_open"] = _to_float(reg["close"].iloc[0]) if len(reg) else np.nan
        odd_t = g[(g["k"] == "tick") & (g["odd"].astype(bool))]
        if len(odd_t):
            first = odd_t.iloc[0]
            r["odd_price"], r["odd_time"] = _to_float(first["close"]), str(first["t"].time())
            t0 = first["t"]
        else:
            r["odd_price"], r["odd_time"], t0 = np.nan, None, None
        books = g[(g["k"] == "bidask") & (g["odd"].astype(bool))]

        def spread(row):
            b, a = _to_float(row["bid"][0]), _to_float(row["ask"][0])
            return b, a, ((a - b) / ((a + b) / 2) * 1e4) if (b > 0 and a > 0) else np.nan

        if len(books):
            ref_t = t0 if t0 is not None else pd.Timestamp.combine(
                books["t"].iloc[0].date(), datetime.strptime(config.FIRST_ODD_MATCH, "%H:%M").time())
            after = books[books["t"] >= ref_t]
            before = books[books["t"] < ref_t]
            if len(after):
                r["odd_bid"], r["odd_ask"], r["odd_spread_bps"] = spread(after.iloc[0])
            if len(before):
                r["odd_pre_spread_bps"] = spread(before.iloc[-1])[2]
        out[code] = r
    res = pd.DataFrame(list(out.values()))
    return res.set_index("stock_id") if len(res) else res
