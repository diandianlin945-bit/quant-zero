"""v2 選拔法（事前登記：事前登記_v2選拔法.md）。三個設計共用：候選只用持有 3 天以上（3d/7d）、
必須通過截斷、打亂兩項檢查與回看窗內的延遲檢查；配重 = 家族權重 ÷ 家族內合格變體數，單一 alpha 上限 20%，多出的留現金。
每個 selector 只讀 day_s（月初）之前的資料。回傳 (chosen, ev, w)。"""
import numpy as np
import pandas as pd
from af import checks
from af.replay import evaluate

HOLDS = ("3d", "7d")
MIN_HIST = 90          # 設計二、三：至少 90 天歷史才給權重，否則全部現金


def _eligible(series, cands, day_s, L, chk, seed):
    ev, ok = {}, []
    for c in cands:
        if c.hold not in HOLDS or c.family.startswith("X"):
            continue
        e = evaluate(series[c.cid], day_s, L, chk[c.cid], seed)
        ev[c.cid] = e
        leak_ok = chk[c.cid]["truncation"] and chk[c.cid]["shuffle"] and e.get("delay", {}).get("pass", False)
        if e["days"] >= L and leak_ok:
            ok.append(c)
    return ok, ev


def _to_alpha_w(fam_w, members, cap):
    w = {}
    for f, x in fam_w.items():
        ms = members.get(f, [])
        for c in ms:
            w[c.cid] = min(cap, x / len(ms))
    return {k: v for k, v in w.items() if v > 0}


def _fam_series(series, cands, day_s):
    fams = {}
    for c in cands:
        if c.hold in HOLDS and not c.family.startswith("X"):
            fams.setdefault(c.family, []).append(series[c.cid].net.loc[series[c.cid].index < day_s])
    return {f: pd.concat(v, axis=1).mean(axis=1) for f, v in fams.items()}


def _tstat(x):
    x = x.dropna()
    if len(x) < MIN_HIST or x.std() == 0:
        return np.nan
    return float(x.mean() / x.std() * np.sqrt(len(x)))


def make_d1(cap=0.20):
    """設計一｜剔除而非挑選：合格者中回看夏普最差的 1/3 剔除，成本加倍後不為正的剔除，其餘按家族等權。"""
    def sel(series, cands, day_s, L, chk, scfg, seed):
        ok, ev = _eligible(series, cands, day_s, L, chk, seed)
        ok = [c for c in ok if ev[c.cid]["net2_sum"] > 0]
        ok.sort(key=lambda c: (ev[c.cid]["sharpe"], c.cid))
        keep = ok[len(ok) // 3:]                 # 剔除最差的三分之一（無條件捨去）
        mem = {}
        for c in keep:
            mem.setdefault(c.family, []).append(c)
        fam_w = {f: 1.0 / len(mem) for f in mem} if mem else {}
        w = _to_alpha_w(fam_w, mem, cap)
        return [c for c in keep if c.cid in w], ev, w
    return sel


def make_d2(cap=0.20, step=0.5):
    """設計二｜慢速家族權重：家族（3d/7d 變體等權）從 2022-01 起累積到月初的日報酬 t 值，負的給 0，權重 ∝ t；
    每月只往目標走一半（上月權重 × 0.5 ＋ 目標 × 0.5）。"""
    prev = {}
    def sel(series, cands, day_s, L, chk, scfg, seed):
        ok, ev = _eligible(series, cands, day_s, L, chk, seed)
        fs = _fam_series(series, cands, day_s)
        t = {f: _tstat(x) for f, x in fs.items()}
        pos = {f: v for f, v in t.items() if np.isfinite(v) and v > 0}
        tgt = {f: v / sum(pos.values()) for f, v in pos.items()} if pos else {}
        fams = set(tgt) | set(prev)
        fam_w = {f: (1 - step) * prev.get(f, 0.0) + step * tgt.get(f, 0.0) for f in fams} if prev else dict(tgt)
        prev.clear(); prev.update(fam_w)
        mem = {}
        for c in ok:
            mem.setdefault(c.family, []).append(c)
        fam_w = {f: x for f, x in fam_w.items() if f in mem and x > 0}
        w = _to_alpha_w(fam_w, mem, cap)
        for f, v in t.items():
            for c in mem.get(f, []):
                ev[c.cid]["fam_t"] = v
        return [c for c in ok if c.cid in w], ev, w
    return sel


def btc_vol_state(P):
    """每天的波動狀態（只用到前一天）：BTC 過去 30 天日報酬波動 > 它過去 365 天（不足時用全部、至少 120 天）的中位數 → 1（高），否則 0。"""
    j = P.syms.index("BTCUSDT")
    day = P.b // 86400000
    close = pd.Series(P.f["close"][:, j], index=day).groupby(level=0).last()
    vol = np.log(close).diff().rolling(30, min_periods=25).std()
    med = vol.rolling(365, min_periods=120).median()
    st = (vol > med).astype(float).where(med.notna())
    return st.shift(1)        # 第 d 天的狀態只用到 d−1 的收盤


def make_d3(P, cap=0.20):
    """設計三｜看波動狀態：月初的狀態（高／低波動）下，只用歷史上同一狀態的日子算家族 t 值；負的給 0，權重 ∝ t。"""
    st = btc_vol_state(P)
    def sel(series, cands, day_s, L, chk, scfg, seed):
        ok, ev = _eligible(series, cands, day_s, L, chk, seed)
        cur = st.get(day_s, np.nan)
        if not np.isfinite(cur):
            return [], ev, {}
        fs = _fam_series(series, cands, day_s)
        same = st[st == cur].index
        t = {f: _tstat(x.loc[x.index.isin(same)]) for f, x in fs.items()}
        pos = {f: v for f, v in t.items() if np.isfinite(v) and v > 0}
        fam_w = {f: v / sum(pos.values()) for f, v in pos.items()} if pos else {}
        mem = {}
        for c in ok:
            mem.setdefault(c.family, []).append(c)
        fam_w = {f: x for f, x in fam_w.items() if f in mem}
        w = _to_alpha_w(fam_w, mem, cap)
        for c in ok:
            ev[c.cid]["state"] = cur
        return [c for c in ok if c.cid in w], ev, w
    return sel
