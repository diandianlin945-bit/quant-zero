"""第 5 輪：訊號、三條規則、損益、對手、篩選。沒有需要訓練的東西；參數全部在設定檔，事前寫死。"""
import json

import numpy as np
import pandas as pd

from cm.costs import FEE, SLIP, interval_funding, interval_returns, make_bars
from cm.scoring import sharpe, stats
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS, WEEK_MS, to_ms
from experiments.confirm_r4.core import EMPTY_M, as_of, coin_features
from experiments.confirm_r4.universe import LIST
from experiments.state_r1_v2.features import hourly_grid

RULES = ["R1", "R2", "R3"]
ORIGIN = to_ms("2020-01-01")


# ---------- 規則：每天一個讀數 p（0 ～ 1；讀不到 = NaN）→ 每天的部位 ----------
def positions(p, rule, rc, max_missing=3):
    """方向一律是「散戶越偏多，越不做多」。讀不到 → 維持前一天；連續 max_missing 天讀不到 → 空手，之後讀得到時重新開始。"""
    hi, lo, hy, band = rc["hi"], rc["lo"], rc["hysteresis"], rc["r3_band"]
    out = np.zeros(len(p))
    cur, miss, fresh, state = 0.0, 0, True, 0
    for d, x in enumerate(p):
        if not np.isfinite(x):
            miss += 1
            if miss >= max_missing:
                cur, fresh, state = 0.0, True, 0
            out[d] = cur
            continue
        miss = 0
        if rule == "R1":                       # state：1 = 避開中
            if fresh:
                state = 1 if x >= hi else 0
            elif state == 0 and x >= hi:
                state = 1
            elif state == 1 and x <= hi - hy:
                state = 0
            cur = 0.0 if state == 1 else 1.0
        elif rule == "R2":                     # state：+1 多、−1 空、0 空手
            if state == 1 and x >= lo + hy:
                state = 0
            elif state == -1 and x <= hi - hy:
                state = 0
            if state == 0:
                state = 1 if x <= lo else (-1 if x >= hi else 0)
            cur = float(state)
        else:                                  # R3
            target = 1.0 - 2.0 * x
            if abs(target - cur) > band:        # 重新開始時現有部位 = 0，同樣要相差超過門檻才進場
                cur = target
        fresh = False
        out[d] = cur
    return out


def read_times(end_ms, hour):
    """共同日曆上每天的讀取時點（決定時點 = 該小時收盤 + 5 秒），到 end_ms（含）為止。"""
    return np.arange(ORIGIN + hour * HOUR_MS, end_ms + 1, DAY_MS) + KLINE_BUFFER_MS


def coin_signal(k, m, fc, hour, t_end):
    """一個幣在每天讀取時點的 L 百分位（只用該時點已可得的資料）。"""
    F = coin_features(k, m, fc)
    return F["p_L"].reindex(read_times(t_end - KLINE_BUFFER_MS, hour)).values.astype(float)


# ---------- 資料 ----------
class Data:
    def __init__(self, acc, cfg):
        self.cfg = cfg
        self.fixed = list(json.loads(LIST.read_text())["fixed"])
        self.coins = ["BTCUSDT"] + self.fixed
        self.acc = acc
        kb = acc.klines("BTCUSDT")
        self.idx = hourly_grid(kb).index.values                 # 共同時間軸：每小時的決定時點
        self.close_ms = self.idx - KLINE_BUFFER_MS
        n, nc = len(self.idx), len(self.coins)
        self.R, self.F, self.PL = np.full((n, nc), np.nan), np.zeros((n, nc)), np.full((n, nc), np.nan)
        self.tabs = {}
        grid = pd.DataFrame(index=pd.Index(self.idx, name="t"))
        for j, s in enumerate(self.coins):
            k, m, f = self.load(s)
            self.tabs[s] = (k, m)
            self.R[:, j] = interval_returns(make_bars(k)).reindex(self.idx).values
            self.F[:, j] = interval_funding(grid, f).values
            self.PL[:, j] = coin_features(k, m, cfg["features"])["p_L"].reindex(self.idx).values
        self.hour_of = pd.to_datetime(self.close_ms, unit="ms").hour.values
        self.periods = {k: (to_ms(v[0]), to_ms(v[1]) + DAY_MS) for k, v in cfg["periods"].items()}
        self.periods["BC"] = (self.periods["B"][0], self.periods["C"][1])
        self.has_bar = np.isfinite(self.R)

    def load(self, s):
        a = self.acc
        if s == "BTCUSDT":
            return a.klines(s), a.table("metrics_5m", s)[["event_time_ms", "available_time_ms", "all_acct_ratio"]], a.funding(s)
        return a.table("um_klines_1h_multi", s), a.table("lsr_5m", s), a.table("funding_multi", s)

    def pmask(self, name):
        a, b = self.periods[name]
        return (self.close_ms >= a) & (self.close_ms < b)


def day_index(D, hour):
    """每個小時歸屬哪一天的讀數：最近一次（含當下）讀取時點的編號；還沒有讀過 = −1。讀取日曆 = 共同日曆。"""
    rt = read_times(D.close_ms[-1], hour)
    return np.searchsorted(rt, D.idx, side="right") - 1, rt


def signals(D, hour, PL=None):
    """每個幣、每天的讀數（讀取時點的 L 百分位）。"""
    di, rt = day_index(D, hour)
    rows = np.searchsorted(D.idx, rt)
    assert (D.idx[rows] == rt).all()
    PL = D.PL if PL is None else PL
    return PL[rows], di, rt


def active_days(P):
    """每個幣「啟用」的日子：第一次讀到 L 之後。"""
    return np.cumsum(np.isfinite(P), axis=0) > 0


def hourly_pos(daily, di):
    return np.where(di[:, None] >= 0, daily[np.clip(di, 0, None)], 0.0)


def pnl(D, pos, mult=1.0, gross=False, R=None):
    """逐小時損益（地基成本模型）：部位 × 報酬 − 部位 × 資金費率 − 成本倍數 ×（手續費 + 滑價）× 部位變動。缺 K 線的小時 = 空值。"""
    R = D.R if R is None else R
    turn = np.abs(np.diff(pos, axis=0, prepend=0.0))
    if gross:
        return pos * R
    return pos * R - pos * D.F - mult * (FEE + SLIP) * turn


def combine(x, j):
    """j = 0：BTC；j = 'P'：10 幣等權組合（每個幣固定 1/10；沒有部位或缺資料的小時該份算 0）。"""
    return x[:, 0] if j == 0 else np.nansum(x[:, 1:], axis=1) / (x.shape[1] - 1)


OBJ = {"BTC": 0, "P10": "P"}


# ---------- 評估 ----------
def evaluate(D, hour=None, hi=None, lo=None, R=None, with_random=True, seed_off=0, delay=0, detail=True):
    cfg = D.cfg
    hour = cfg["signal"]["read_hour_utc"] if hour is None else hour
    rc = dict(cfg["rules"])
    if hi is not None:
        rc["hi"], rc["lo"] = hi, lo
    P, di, rt = signals(D, hour)
    if delay:
        P = np.vstack([np.full((delay, P.shape[1]), np.nan), P[:-delay]])
    act = active_days(P)
    last_bar = np.array([np.flatnonzero(D.has_bar[:, j]).max() for j in range(P.shape[1])])
    alive = hourly_pos(act.astype(float), di) * (np.arange(len(D.idx))[:, None] <= last_bar[None, :])      # 啟用之後、下市之前
    daily = {r: np.column_stack([positions(P[:, j], r, rc, cfg["signal"]["max_missing_days"]) for j in range(P.shape[1])]) for r in RULES}
    pos = {r: hourly_pos(daily[r], di) * (alive > 0) for r in RULES}
    pos["HOLD"] = alive
    out = {"hour": hour, "hi": rc["hi"], "lo": rc["lo"], "rules": {}, "hold": {}}
    net = {k: {m: pnl(D, v, m, R=R) for m in (1.0, 2.0)} for k, v in pos.items()}
    grs = {k: pnl(D, v, gross=True, R=R) for k, v in pos.items()}
    masks = {p: D.pmask(p) for p in D.periods}
    y22 = masks["y2022"] & (hourly_pos(np.isfinite(P[:, :1]).astype(float), di)[:, 0] > 0) & (D.close_ms >= to_ms("2022-02-01"))
    masks["y2022"] = masks["y2022"] & (np.maximum.accumulate(y22) > 0)             # 2022：BTC 的 L 重新排得出名次之後
    def cell(x, m):
        return stats(x[m]) if detail else {"sharpe": sharpe(x[m])}
    for name in list(RULES) + ["HOLD"]:
        res = {}
        for o, j in OBJ.items():
            ro = {}
            for p, m in masks.items():
                c = cell(combine(net[name][1.0], j), m)
                c["hours_in_market"] = int((np.abs(pos[name][m][:, [0]] if j == 0 else pos[name][m][:, 1:]).sum(axis=1) > 0).sum())
                c["sharpe_cost_x2"] = sharpe(combine(net[name][2.0], j)[m])
                if detail:
                    c["sharpe_gross"] = sharpe(combine(grs[name], j)[m])
                    c["ann_return_cost_x2"] = stats(combine(net[name][2.0], j)[m])["ann_return"]
                ro[p] = c
            res[o] = ro
        if name == "HOLD":
            out["hold"] = res
        else:
            out["rules"][name] = {"perf": res}
    # 交易次數、在場時間、平均持有天數（甲 + 乙 + 丙三段內）
    dm = np.zeros(len(rt), bool)
    for p in ("A", "B", "C"):
        a, b = D.periods[p]
        dm |= (rt - KLINE_BUFFER_MS >= a) & (rt - KLINE_BUFFER_MS < b)
    for r in RULES:
        dz = daily[r] * act
        chg = np.abs(np.diff(dz, axis=0, prepend=0.0)) > 1e-12
        tr, inm, hold = [], [], []
        for j in range(dz.shape[1]):
            use = dm & act[:, j]                              # 三段內、該幣已啟用的日子
            if not use.any():
                tr.append(None); inm.append(None); hold.append(None)
                continue
            x = dz[use, j]
            n_adj = int(chg[use, j].sum())
            tr.append(float(n_adj / (use.sum() / 365.0)))
            inm.append(float(np.abs(x).mean()))
            if r == "R3":
                hold.append(float(len(x) / n_adj) if n_adj else None)
            else:
                on = x != 0
                starts = int((on & ~np.r_[False, on[:-1]]).sum())
                hold.append(float(on.sum() / starts) if starts else None)
        avg = lambda v: float(np.mean([q for q in v if q is not None])) if any(q is not None for q in v) else None
        out["rules"][r]["activity"] = {"BTC": {"trades_per_year": tr[0], "time_in_market": inm[0], "avg_hold_days": hold[0]},
                                       "P10": {"trades_per_year": avg(tr[1:]), "time_in_market": avg(inm[1:]), "avg_hold_days": avg(hold[1:])}}
    # 隨機空手（只對 R1）：乙 + 丙段內，把每天「在場 / 空手」的序列整段環狀平移隨機天數（所有幣同一個平移量）
    if with_random:
        a, b = D.periods["BC"]
        dsel = np.flatnonzero((rt - KLINE_BUFFER_MS >= a) & (rt - KLINE_BUFFER_MS < b))
        N = len(dsel)
        hm = masks["BC"]
        rows = np.flatnonzero(hm)
        dloc = di[rows] - dsel[0]                             # 期間內每個小時對應期間內第幾天（期間開頭、第一次讀數之前的小時 = −1）
        shifts = np.random.default_rng(cfg["seed"] + 77 + seed_off).integers(1, N, size=cfg["screen"]["random_n"])
        base = daily["R1"][dsel] * act[dsel]
        Rr = (D.R if R is None else R)[rows]
        prev = pos["R1"][rows[0] - 1] if rows[0] > 0 else np.zeros(base.shape[1])
        sh = {"BTC": [], "P10": []}
        al = alive[rows] > 0
        for s in shifts:
            q = np.roll(base, -int(s), axis=0)
            ph = np.where(dloc[:, None] >= 0, q[np.clip(dloc, 0, None)], prev[None, :]) * al
            x = ph * Rr - ph * D.F[rows] - (FEE + SLIP) * np.abs(np.diff(ph, axis=0, prepend=prev[None, :]))
            for o, j in OBJ.items():
                sh[o].append(sharpe(combine(x, j)))
        pct = cfg["screen"]["random_pct"]
        out["rules"]["R1"]["random_flat"] = {o: {"p90": float(np.percentile(v, pct)), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                                                 "share_below_actual": float(np.mean(np.array(v) < out["rules"]["R1"]["perf"][o]["BC"]["sharpe"])),
                                                 "n": len(v), "days": int(N)} for o, v in sh.items()}
    screen(out, cfg, with_random)
    out["_pnl"] = {k: {o: combine(net[k][1.0], j) for o, j in OBJ.items()} for k in pos}
    out["_daily"], out["_P"], out["_rt"] = daily, P, rt
    return out


def screen(out, cfg, with_random=True):
    """事先寫死的淘汰規則（規格 2.6）。某一格沒有資料（該段完全沒有部位，例如 10 幣組合的甲段）：
    主要讀法 = 這一格算「不符」（最嚴格）；另列讀法 = 只看算得出來的格子。兩種讀法都只允許一格不符。"""
    sc = cfg["screen"]
    for r in RULES:
        d = out["rules"][r]
        cells = {}
        for o in OBJ:
            for p in ("A", "B", "C"):
                if out["hold"][o][p].get("hours_in_market", 1) == 0:
                    cells[f"{o}|{p}"] = None
                    continue
                s = d["perf"][o][p]["sharpe"]
                cells[f"{o}|{p}"] = bool(s > out["hold"][o][p]["sharpe"]) if r == "R1" else bool(s > 0)
        failed_strict = sum(v is not True for v in cells.values())
        failed_avail = sum(v is False for v in cells.values())
        c1, c1_alt = failed_strict <= sc["max_failed_cells"], failed_avail <= sc["max_failed_cells"]
        c2d = {o: (bool(d["perf"][o]["BC"]["sharpe_cost_x2"] > out["hold"][o]["BC"]["sharpe_cost_x2"]) if r == "R1"
                   else bool(d["perf"][o]["BC"]["sharpe_cost_x2"] > 0)) for o in OBJ}
        c2 = all(c2d.values())
        if r == "R1":
            c3d = {o: bool(d["perf"][o]["BC"]["sharpe"] > d["random_flat"][o]["p90"]) for o in OBJ} if with_random and "random_flat" in d else {}
            c3 = any(c3d.values()) if c3d else None
        else:
            c3d, c3 = {}, True
        c4d = {o: bool(d["activity"][o]["trades_per_year"] is not None and d["activity"][o]["trades_per_year"] < sc["max_trades_per_year"]) for o in OBJ}
        c4 = all(c4d.values())
        rest = bool(c2 and c3 and c4)
        d["screen"] = {"cells": cells, "cells_missing": int(sum(v is None for v in cells.values())), "cells_failed_strict": int(failed_strict),
                       "cells_failed_available_only": int(failed_avail), "c1": bool(c1), "c1_available_only": bool(c1_alt), "c2_detail": c2d, "c2": bool(c2),
                       "c3_detail": c3d, "c3": c3, "c4_detail": c4d, "c4": bool(c4), "selected": bool(c1 and rest), "selected_available_only": bool(c1_alt and rest),
                       "tiebreak": float(np.mean([d["perf"][o]["BC"]["sharpe_cost_x2"] for o in OBJ]))}
    for key, name in (("selected", "selected"), ("selected_available_only", "selected_available_only")):
        sel = [r for r in RULES if out["rules"][r]["screen"][key]]
        out[name] = sel
        out["frozen" if key == "selected" else "frozen_available_only"] = max(sel, key=lambda r: out["rules"][r]["screen"]["tiebreak"]) if sel else None


def shuffled_R(D, seed):
    """打亂測試：2021-02 ～ 2024-12 的逐小時報酬以「週」為單位整塊換位置（不放回；所有幣同一個換法）。訊號與部位留在原位。"""
    R = D.R.copy()
    a, b = D.periods["A"][0], D.periods["C"][1]
    pos = np.flatnonzero((D.close_ms >= a) & (D.close_ms < b))
    w = (D.close_ms[pos] - a) // WEEK_MS
    full = [pos[w == k] for k in np.unique(w) if (w == k).sum() == 168]
    perm = np.random.default_rng(seed).permutation(len(full))
    R[np.concatenate(full)] = D.R[np.concatenate([full[k] for k in perm])]
    return R


def strip(o):
    """拿掉不存檔的大陣列。"""
    return {k: v for k, v in o.items() if not k.startswith("_")}
