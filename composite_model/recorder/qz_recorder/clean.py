"""raw -> clean. Clean files are derived data: they can be deleted and rebuilt from raw.

Output: ``clean/<data_type>/<YYYY-MM-DD>.parquet`` (zstd), one file per data type
and UTC date (date of our receive time, same split as raw).

Every clean table starts with the two mandatory time columns (UTC, integer ms):

* ``event_time_ms``      - the time the data describes (exchange timestamp when the
  source provides one; otherwise our receive time, see each 資料說明 file);
* ``available_time_ms``  - the earliest time WE had the data = our receive time.

The build is deterministic: same raw in -> identical table out.
"""
from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .storage import iter_raw_records, raw_files_for
from .timeutil import add_days


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> int | None:
    try:
        if v is None or v == "":
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


T_MS = pa.int64()
F = pa.float64()
S = pa.string()
LF = pa.list_(pa.float64())

# ---------------------------------------------------------------------------
# transforms: each takes raw records of one date and returns (rows, errors)
# ---------------------------------------------------------------------------

ORDERBOOK_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("snapshot_time_ms", T_MS),
    ("transaction_time_ms", T_MS), ("symbol", S),
    ("first_update_id", pa.int64()), ("last_update_id", pa.int64()), ("prev_last_update_id", pa.int64()),
    ("best_bid", F), ("best_ask", F), ("mid", F), ("spread", F),
    ("n_bids", pa.int32()), ("n_asks", pa.int32()),
    ("bid_prices", LF), ("bid_qtys", LF), ("ask_prices", LF), ("ask_qtys", LF),
])


def t_orderbook(records: Iterable[dict], prev: Iterable[dict] = ()) -> tuple[list[dict], int]:
    rows, errors = [], 0
    for rec in records:
        try:
            msg = json.loads(rec["raw"])
            d = msg.get("data", msg)
            bids = [(float(p), float(q)) for p, q in d["b"]]
            asks = [(float(p), float(q)) for p, q in d["a"]]
            bb = bids[0][0] if bids else None
            ba = asks[0][0] if asks else None
            rows.append({
                "event_time_ms": int(d["E"]), "available_time_ms": rec["recv_time_ms"],
                "snapshot_time_ms": _i(rec["meta"].get("snapshot_time_ms")),
                "transaction_time_ms": _i(d.get("T")), "symbol": str(d.get("s") or rec["meta"].get("symbol")),
                "first_update_id": _i(d.get("U")), "last_update_id": _i(d.get("u")),
                "prev_last_update_id": _i(d.get("pu")),
                "best_bid": bb, "best_ask": ba,
                "mid": (bb + ba) / 2 if bb is not None and ba is not None else None,
                "spread": ba - bb if bb is not None and ba is not None else None,
                "n_bids": len(bids), "n_asks": len(asks),
                "bid_prices": [p for p, _ in bids], "bid_qtys": [q for _, q in bids],
                "ask_prices": [p for p, _ in asks], "ask_qtys": [q for _, q in asks],
            })
        except (ValueError, KeyError, TypeError, IndexError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["symbol"]))
    return rows, errors


BINANCE_OI_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("symbol", S), ("open_interest", F),
])


def t_binance_oi(records, prev=()):
    rows, errors = [], 0
    for rec in records:
        try:
            d = json.loads(rec["raw"])
            rows.append({"event_time_ms": int(d["time"]), "available_time_ms": rec["recv_time_ms"],
                         "symbol": str(d["symbol"]), "open_interest": float(d["openInterest"])})
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["symbol"]))
    return rows, errors


LS_RATIO_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("symbol", S), ("ratio_type", S), ("period", S),
    ("long_short_ratio", F), ("long_share", F), ("short_share", F),
    ("times_seen", pa.int32()), ("value_changed_later", pa.bool_()),
])


def _ls_items(rec):
    meta = rec["meta"]
    for it in json.loads(rec["raw"]):
        ts = int(it["timestamp"])
        vals = (_f(it.get("longShortRatio")), _f(it.get("longAccount", it.get("longPosition"))),
                _f(it.get("shortAccount", it.get("shortPosition"))))
        yield (meta.get("ratio_type"), str(it.get("symbol") or meta.get("symbol")), ts), vals


def t_ls_ratio(records, prev=()):
    """One row per (ratio_type, symbol, bar): the FIRST time we received that bar."""
    seen_before: set = set()
    for rec in prev:
        try:
            for key, _ in _ls_items(rec):
                seen_before.add(key)
        except (ValueError, KeyError, TypeError):
            pass
    first: dict[tuple, dict] = {}
    errors = 0
    for rec in sorted(records, key=lambda r: r["recv_time_ms"]):
        try:
            items = list(_ls_items(rec))
        except (ValueError, KeyError, TypeError):
            errors += 1
            continue
        for key, vals in items:
            if key in seen_before:
                continue
            row = first.get(key)
            if row is None:
                first[key] = {
                    "event_time_ms": key[2], "available_time_ms": rec["recv_time_ms"], "symbol": key[1],
                    "ratio_type": key[0], "period": rec["meta"].get("period"),
                    "long_short_ratio": vals[0], "long_share": vals[1], "short_share": vals[2],
                    "times_seen": 1, "value_changed_later": False, "_vals": vals,
                }
            else:
                row["times_seen"] += 1
                if vals != row["_vals"]:
                    row["value_changed_later"] = True
    rows = sorted(first.values(), key=lambda r: (r["available_time_ms"], r["symbol"], r["ratio_type"],
                                                 r["event_time_ms"]))
    for r in rows:
        r.pop("_vals")
    return rows, errors


LIQ_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("trade_time_ms", T_MS), ("symbol", S),
    ("side", S), ("order_type", S), ("time_in_force", S), ("orig_qty", F), ("price", F), ("avg_price", F),
    ("order_status", S), ("last_filled_qty", F), ("cum_filled_qty", F),
])


def t_liquidations(records, prev=()):
    rows, errors = [], 0
    for rec in records:
        try:
            msg = json.loads(rec["raw"])
            d = msg.get("data", msg)
            o = d["o"]
            rows.append({
                "event_time_ms": int(d["E"]), "available_time_ms": rec["recv_time_ms"],
                "trade_time_ms": _i(o.get("T")), "symbol": str(o["s"]), "side": o.get("S"),
                "order_type": o.get("o"), "time_in_force": o.get("f"), "orig_qty": _f(o.get("q")),
                "price": _f(o.get("p")), "avg_price": _f(o.get("ap")), "order_status": o.get("X"),
                "last_filled_qty": _f(o.get("l")), "cum_filled_qty": _f(o.get("z")),
            })
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["symbol"]))
    return rows, errors


OKX_OI_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("symbol", S), ("inst_id", S), ("inst_type", S),
    ("oi_contracts", F), ("oi_ccy", F), ("oi_usd", F),
])


def t_okx_oi(records, prev=()):
    rows, errors = [], 0
    for rec in records:
        try:
            d = json.loads(rec["raw"])
            for it in d["data"]:
                rows.append({
                    "event_time_ms": int(it["ts"]), "available_time_ms": rec["recv_time_ms"],
                    "symbol": rec["meta"].get("symbol"), "inst_id": it.get("instId"),
                    "inst_type": it.get("instType"), "oi_contracts": _f(it.get("oi")),
                    "oi_ccy": _f(it.get("oiCcy")), "oi_usd": _f(it.get("oiUsd")),
                })
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["inst_id"] or ""))
    return rows, errors


ANN_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("body_available_time_ms", T_MS),
    ("claimed_publish_time_ms", T_MS), ("prev_poll_time_ms", T_MS), ("baseline", pa.bool_()),
    ("source", S), ("ann_id", S), ("category", S), ("title", S), ("url", S),
    ("body", S), ("body_status", S), ("body_chars", pa.int32()),
])


def t_announcements(records, prev=()):
    """One row per NEW announcement. Times are OUR receive times, never the publish time."""
    rows, errors = [], 0
    for rec in records:
        if rec.get("kind") != "detail":
            continue
        try:
            m = rec["meta"]
            first_seen = int(m["first_seen_recv_time_ms"])
            status = m.get("detail_status", "")
            body = ""
            if status == "ok" and rec.get("raw"):
                body = extract_body_text(rec["raw"], m.get("detail_content_type", ""))
            rows.append({
                "event_time_ms": first_seen, "available_time_ms": first_seen,
                "body_available_time_ms": rec["recv_time_ms"] if status == "ok" else None,
                "claimed_publish_time_ms": _i(m.get("claimed_publish_time_ms")),
                "prev_poll_time_ms": _i(m.get("prev_poll_recv_time_ms")),
                "baseline": bool(m.get("baseline")), "source": m.get("source"), "ann_id": str(m.get("id")),
                "category": _s(m.get("ann_type") or m.get("catalog_name")), "title": _s(m.get("title")),
                "url": _s(m.get("url")), "body": body, "body_status": status, "body_chars": len(body),
            })
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["source"] or "", r["ann_id"]))
    return rows, errors


def _s(v) -> str | None:
    return None if v is None else str(v)


STABLE_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("stablecoin_id", S), ("symbol", S), ("name", S),
    ("peg_type", S), ("peg_mechanism", S), ("circulating", F), ("circulating_prev_day", F),
    ("circulating_prev_week", F), ("circulating_prev_month", F), ("price", F), ("n_chains", pa.int32()),
])


def _peg_amount(obj, peg_type):
    if not isinstance(obj, dict):
        return _f(obj)
    if peg_type in obj:
        return _f(obj[peg_type])
    vals = [_f(v) for v in obj.values()]
    vals = [v for v in vals if v is not None]
    return vals[0] if len(vals) == 1 else None


def t_stablecoins(records, prev=()):
    rows, errors = [], 0
    for rec in records:
        try:
            d = json.loads(rec["raw"])
            for a in d["peggedAssets"]:
                peg = a.get("pegType")
                rows.append({
                    "event_time_ms": rec["recv_time_ms"], "available_time_ms": rec["recv_time_ms"],
                    "stablecoin_id": _s(a.get("id")), "symbol": _s(a.get("symbol")), "name": _s(a.get("name")),
                    "peg_type": _s(peg), "peg_mechanism": _s(a.get("pegMechanism")),
                    "circulating": _peg_amount(a.get("circulating"), peg),
                    "circulating_prev_day": _peg_amount(a.get("circulatingPrevDay"), peg),
                    "circulating_prev_week": _peg_amount(a.get("circulatingPrevWeek"), peg),
                    "circulating_prev_month": _peg_amount(a.get("circulatingPrevMonth"), peg),
                    "price": _f(a.get("price")),
                    "n_chains": len(a["chains"]) if isinstance(a.get("chains"), list) else None,
                })
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], -(r["circulating"] or 0.0), r["stablecoin_id"] or ""))
    return rows, errors


HL_SCHEMA = pa.schema([
    ("event_time_ms", T_MS), ("available_time_ms", T_MS), ("coin", S), ("open_interest", F),
    ("open_interest_usd", F), ("funding", F), ("premium", F), ("mark_px", F), ("oracle_px", F), ("mid_px", F),
    ("prev_day_px", F), ("day_ntl_vlm", F), ("max_leverage", pa.int32()), ("is_delisted", pa.bool_()),
])


def t_hyperliquid(records, prev=()):
    rows, errors = [], 0
    for rec in records:
        try:
            meta, ctxs = json.loads(rec["raw"])
            for u, c in zip(meta["universe"], ctxs):
                oi, mark = _f(c.get("openInterest")), _f(c.get("markPx"))
                rows.append({
                    "event_time_ms": rec["recv_time_ms"], "available_time_ms": rec["recv_time_ms"],
                    "coin": str(u["name"]), "open_interest": oi,
                    "open_interest_usd": oi * mark if oi is not None and mark is not None else None,
                    "funding": _f(c.get("funding")), "premium": _f(c.get("premium")), "mark_px": mark,
                    "oracle_px": _f(c.get("oraclePx")), "mid_px": _f(c.get("midPx")),
                    "prev_day_px": _f(c.get("prevDayPx")), "day_ntl_vlm": _f(c.get("dayNtlVlm")),
                    "max_leverage": _i(u.get("maxLeverage")), "is_delisted": bool(u.get("isDelisted", False)),
                })
        except (ValueError, KeyError, TypeError):
            errors += 1
    rows.sort(key=lambda r: (r["available_time_ms"], r["coin"]))
    return rows, errors


# data_type -> (transform, schema, needs_previous_day)
TRANSFORMS: dict[str, tuple[Callable, pa.Schema, bool]] = {
    "binance_orderbook": (t_orderbook, ORDERBOOK_SCHEMA, False),
    "binance_open_interest": (t_binance_oi, BINANCE_OI_SCHEMA, False),
    "binance_long_short_ratio": (t_ls_ratio, LS_RATIO_SCHEMA, True),
    "binance_liquidations": (t_liquidations, LIQ_SCHEMA, False),
    "okx_open_interest": (t_okx_oi, OKX_OI_SCHEMA, False),
    "announcements": (t_announcements, ANN_SCHEMA, False),
    "stablecoin_supply": (t_stablecoins, STABLE_SCHEMA, False),
    "hyperliquid_overview": (t_hyperliquid, HL_SCHEMA, False),
}


# ---------------------------------------------------------------------------
# announcement body extraction (best effort; raw is kept so this can improve)
# ---------------------------------------------------------------------------

class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "header", "form", "button"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._article = 0
        self.all: list[str] = []
        self.article: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "article":
            self._article += 1
        if tag in self.BLOCK:
            self._emit("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "article" and self._article:
            self._article -= 1
        if tag in self.BLOCK:
            self._emit("\n")

    def handle_data(self, data):
        if not self._skip:
            self._emit(data)

    def _emit(self, s):
        self.all.append(s)
        if self._article:
            self.article.append(s)


def _squash(text: str) -> str:
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
        p.close()
    except Exception:  # noqa: BLE001 - malformed HTML: keep what we have
        pass
    art = _squash("".join(p.article))
    return art if len(art) >= 40 else _squash("".join(p.all))


def _collect_text_nodes(node, out: list[str]) -> None:
    if isinstance(node, dict):
        if isinstance(node.get("text"), str):
            out.append(node["text"])
        for v in node.values():
            if isinstance(v, (dict, list)):
                _collect_text_nodes(v, out)
        if node.get("tag") in ("p", "div", "li", "h1", "h2", "h3", "br"):
            out.append("\n")
    elif isinstance(node, list):
        for v in node:
            _collect_text_nodes(v, out)


def extract_body_text(raw: str, content_type: str = "", max_chars: int = 200_000) -> str:
    """Plain text of an announcement body from the raw detail response (JSON or HTML)."""
    text = raw.lstrip()
    if text.startswith("{") or "json" in content_type.lower():
        try:
            d = json.loads(text)
            data = d.get("data", d) if isinstance(d, dict) else d
            body = None
            if isinstance(data, dict):
                body = data.get("body") or data.get("content") or data.get("contentJson")
            if isinstance(body, str):
                b = body.lstrip()
                if b.startswith(("{", "[")):
                    try:
                        out: list[str] = []
                        _collect_text_nodes(json.loads(b), out)
                        return _squash("".join(out))[:max_chars]
                    except ValueError:
                        pass
                if "<" in b and ">" in b:
                    return html_to_text(b)[:max_chars]
                return _squash(b)[:max_chars]
            if isinstance(body, (dict, list)):
                out = []
                _collect_text_nodes(body, out)
                return _squash("".join(out))[:max_chars]
            return ""
        except ValueError:
            pass
    return html_to_text(raw)[:max_chars]


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def clean_path(clean_root: Path, data_type: str, date: str) -> Path:
    return Path(clean_root) / data_type / f"{date}.parquet"


def build_clean(raw_root: Path, clean_root: Path, data_type: str, date: str,
                compression_level: int = 9) -> dict[str, Any]:
    """(Re)build one clean file from raw. Safe to run any number of times."""
    if data_type not in TRANSFORMS:
        return {"data_type": data_type, "date": date, "status": "no_transform"}
    transform, schema, needs_prev = TRANSFORMS[data_type]
    files = raw_files_for(raw_root, data_type, date)
    if not files:
        return {"data_type": data_type, "date": date, "status": "no_raw"}
    n_lines = 0

    def counted():                      # stream the raw lines: never hold a whole day of raw text in memory
        nonlocal n_lines
        for rec in iter_raw_records(raw_root, data_type, date):
            n_lines += 1
            yield rec

    prev = iter_raw_records(raw_root, data_type, add_days(date, -1)) if needs_prev else ()
    rows, errors = transform(counted(), prev)
    table = pa.Table.from_pylist(rows, schema=schema).replace_schema_metadata({
        "data_type": data_type, "date": date, "recorder_version": __version__,
        "raw_lines": str(n_lines), "parse_errors": str(errors),
        "time_rule": "all times are UTC epoch milliseconds (int64)",
    })
    out = clean_path(clean_root, data_type, date)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    pq.write_table(table, tmp, compression="zstd", compression_level=compression_level)
    os.replace(tmp, out)
    return {"data_type": data_type, "date": date, "status": "ok", "rows": len(rows), "raw_lines": n_lines,
            "parse_errors": errors, "path": str(out), "bytes": out.stat().st_size}
