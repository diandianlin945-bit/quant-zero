"""第 3 輪：20 個候選特徵（規格 2.3）。每小時收盤後計算，只用可得資料；全部換成「過去 180 天排名百分位」。
輸入一律是帶「可得時間」的表；截斷測試會把每張表砍到時點 t 再重算。缺漏不補值。"""
import numpy as np
import pandas as pd

from cm import rolling as RW
from cm.timeutil import DAY_MS, HOUR_MS, KLINE_BUFFER_MS
from experiments.state_r1_v2.features import hourly_grid
from experiments.state_r2.features import build_features as price_features

FEATURES = [
    # 代號, 類別, 白話名稱
    ("trend72", "價格", "趨勢強度 72 小時"),
    ("vol24", "價格", "短波動 24 小時"),
    ("volchg", "價格", "波動變化（24 小時 ÷ 720 小時）"),
    ("fund", "價格", "資金費率水位（最近 21 次平均）"),
    ("volheat", "價格", "成交量熱度"),
    ("tbi24", "價格", "主動買賣量差 24 小時"),
    ("tbi72", "價格", "主動買賣量差 72 小時"),
    ("oi_chg24", "持倉", "持倉量 24 小時變化率"),
    ("oi_chg72", "持倉", "持倉量 72 小時變化率"),
    ("oi_vol", "持倉", "持倉量 ÷ 過去 24 小時成交量"),
    ("oi_chg_sign", "持倉", "持倉量 24 小時變化率 × 過去 24 小時報酬的正負號"),
    ("top_pos", "多空比", "大戶持倉多空比"),
    ("top_acct", "多空比", "大戶帳戶多空比"),
    ("all_acct", "多空比", "全體帳戶多空比"),
    ("top_vs_all", "多空比", "大戶與散戶的落差"),
    ("premium24", "價差", "溢價指數過去 24 小時平均"),
    ("spot_perp_vol", "價差", "現貨成交量 ÷ 永續成交量（過去 24 小時）"),
    ("eth_rel72", "跨幣", "ETH 相對 BTC 的過去 72 小時報酬"),
    ("breadth72", "跨幣", "廣度：樣本幣過去 72 小時報酬為正的比例"),
    ("stable_chg7d", "穩定幣", "穩定幣總供給的 7 天變化率"),
]
NAMES = [f[0] for f in FEATURES]
OLD = NAMES[:7]                       # 前兩輪用過的 7 個
NEW = NAMES[7:]                       # 第 8 ～ 20 個
_PRICE_RAW = {"trend72": "raw_trend", "vol24": "raw_vol24", "volchg": "raw_volchg", "fund": "raw_fund", "volheat": "raw_volheat",
              "tbi24": "raw_tbi24", "tbi72": "raw_tbi72"}


def _latest(table, cols, grid, max_age_ms):
    """每個決定時點、每一欄各自取「已可得的最新一筆有效觀測值」（有效 = 有數字而且大於 0 的不強求，由呼叫端決定）；
    那一筆若比決定時點早超過 max_age 才可得，視為沒有資料。不補值、不內插。"""
    out = pd.DataFrame(np.nan, index=grid, columns=cols)
    for c in cols:
        ok = np.isfinite(table[c].values.astype(float)) if len(table) else np.zeros(0, bool)
        if not ok.any():
            continue
        a, v = table["available_time_ms"].values[ok], table[c].values[ok].astype(float)
        j = np.searchsorted(a, grid, side="right") - 1
        fresh = (j >= 0) & (grid - a[np.clip(j, 0, None)] <= max_age_ms)
        out[c] = np.where(fresh, v[np.clip(j, 0, None)], np.nan)
    return out


def _on_grid(table, cols, grid):
    """與 K 線同一時間規則（可得時間 = 該小時結束 + 5 秒）的表，對到決定時點上；沒有的小時留空。"""
    t = table.drop_duplicates("available_time_ms").set_index("available_time_ms")
    return t[cols].reindex(grid)


def breadth(pc, pq, grid, fc):
    """樣本幣 = 每月第一天 00:00 UTC 重選：已上市滿 90 天、過去 30 天成交額前 30 名的 USDT 永續。只用當時可得資料。"""
    syms = [c for c in pc.columns if c not in ("event_time_ms", "available_time_ms")]
    C = _on_grid(pc, syms, grid).values.astype(float)
    Q = _on_grid(pq, syms, grid).values.astype(float)
    n = len(grid)
    out = np.full(n, np.nan)
    if n == 0 or not syms:
        return out, []
    have = np.isfinite(C)
    first = np.where(have.any(axis=0), have.argmax(axis=0), n + 10 ** 9)      # 每個幣第一根 K 線所在的列
    close_ms = grid - KLINE_BUFFER_MS
    month = pd.to_datetime(close_ms, unit="ms")
    is_start = (month.day == 1) & (month.hour == 0)
    starts = np.flatnonzero(is_start)
    T, top, min_valid = fc["breadth_ret_hours"], fc["breadth_top_n"], fc["breadth_min_valid"]
    listed, turn_h = fc["breadth_listed_days"] * 24, fc["breadth_turnover_days"] * 24
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(C)
    picks = []
    for a, i in enumerate(starts):
        if i + 1 < turn_h:
            continue
        elig = first <= i - listed
        tv = np.nansum(Q[i + 1 - turn_h: i + 1], axis=0)
        tv = np.where(elig & (tv > 0), tv, -np.inf)
        order = np.argsort(-tv, kind="stable")
        sel = order[:top][np.isfinite(tv[order[:top]])]
        end = starts[a + 1] if a + 1 < len(starts) else n
        picks.append({"start_ms": int(close_ms[i]), "symbols": [syms[k] for k in sel]})
        if len(sel) == 0:
            continue
        rows = np.arange(i, end)
        rows = rows[rows >= T]
        r = lc[rows][:, sel] - lc[rows - T][:, sel]
        valid = np.isfinite(r)
        nv = valid.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (r > 0).sum(axis=1) / nv
        out[rows] = np.where(nv >= min_valid, b, np.nan)
    return out, picks


def raw_features(tb: dict, fc: dict):
    """tb：{'k' BTC 永續 K 線, 'f' 資金費率, 'm' 持倉量與多空比, 'prem' 溢價指數, 'spot' 現貨 K 線,
            'pc' / 'pq' 其他幣收盤價 / 成交額寬表, 'st' 穩定幣供給}。回傳 (原始值表, 廣度的每月樣本)。"""
    k = tb["k"]
    g = hourly_grid(k)
    grid = g.index.values
    have = g["close"].notna().values
    P = price_features(k, tb["f"], fc["price"])
    raw = pd.DataFrame(index=g.index)
    for nme, col in _PRICE_RAW.items():
        raw[nme] = P[col]
    lc = np.log(g["close"].astype(float))
    vol = g["volume"].astype(float)
    # 持倉量、多空比：取已可得的最新一筆（5 分鐘資料；時間戳 + 5 分鐘才可得）
    mt = tb["m"].copy()
    for c in ("oi", "top_pos_ratio", "top_acct_ratio", "all_acct_ratio"):
        mt[c] = mt[c].where(mt[c] > 0)                      # 0 或負值不是有效觀測
    m = _latest(mt, ["oi", "top_pos_ratio", "top_acct_ratio", "all_acct_ratio"], grid, fc["metrics_max_age_minutes"] * 60_000)
    oi = m["oi"]
    raw["oi_chg24"] = oi / oi.shift(24) - 1
    raw["oi_chg72"] = oi / oi.shift(72) - 1
    raw["oi_vol"] = oi / RW.rsum(vol, 24)
    raw["oi_chg_sign"] = raw["oi_chg24"] * np.sign(lc - lc.shift(24))
    raw["top_pos"], raw["top_acct"], raw["all_acct"] = m["top_pos_ratio"], m["top_acct_ratio"], m["all_acct_ratio"]
    raw["top_vs_all"] = np.log(raw["top_pos"]) - np.log(raw["all_acct"])
    # 溢價指數：過去 24 小時所有 1 分鐘收盤值的平均（分鐘數 ≥ 99% 才算）
    pr = _on_grid(tb["prem"], ["sum_1m_close", "n_minutes"], grid)
    s24 = pr["sum_1m_close"].rolling(24, min_periods=1).sum()
    n24 = pr["n_minutes"].rolling(24, min_periods=1).sum()
    raw["premium24"] = (s24 / n24).where((n24 >= RW.min_obs(24 * 60)) & pr["n_minutes"].notna())
    # 現貨成交量 ÷ 永續成交量（都以 BTC 計）；現貨成交量為 0 的 K 線視為缺資料
    sp = _on_grid(tb["spot"], ["volume"], grid)["volume"]
    sp = sp.where(sp > 0)
    raw["spot_perp_vol"] = RW.rsum(sp, 24) / RW.rsum(vol, 24)
    # ETH 相對 BTC
    eth = _on_grid(tb["pc"], ["ETHUSDT"], grid)["ETHUSDT"] if "ETHUSDT" in tb["pc"].columns else pd.Series(np.nan, index=g.index)
    le = np.log(eth.astype(float))
    raw["eth_rel72"] = (le - le.shift(72)) - (lc - lc.shift(72))
    # 廣度
    b, picks = breadth(tb["pc"], tb["pq"], grid, fc)
    raw["breadth72"] = b
    # 穩定幣：資料日的次日 00:00 UTC 才可得；7 天變化率 = 最新可得那一天 ÷ 再往前 7 天 − 1
    st = tb["st"]
    if len(st):
        v = pd.Series(st["usd_pegged_supply"].values, index=st["event_time_ms"].values)
        chg = v / v.reindex(v.index - 7 * DAY_MS).values - 1
        tt = pd.DataFrame({"available_time_ms": st["available_time_ms"].values, "chg": chg.values})
        raw["stable_chg7d"] = _latest(tt, ["chg"], grid, fc["daily_max_age_hours"] * HOUR_MS)["chg"].values
    else:
        raw["stable_chg7d"] = np.nan
    raw[~have] = np.nan                 # 當下這根 BTC K 線不在 → 當下所有特徵不可用
    return raw[NAMES], picks


def build_features(tb: dict, fc: dict) -> pd.DataFrame:
    """回傳：raw_<代號>（原始值）、p_<代號>（過去 180 天排名百分位，0 ～ 1）。索引 = 決定時點（毫秒）。"""
    raw, _ = raw_features(tb, fc)
    W, M = fc["rank_hours"], int(round(fc["rank_min_frac"] * fc["rank_hours"]))
    roll = raw.rolling(W, min_periods=M)
    pct = (roll.rank() - 0.5) / roll.count()
    pct = pct.where(raw.notna())
    out = pd.DataFrame(index=raw.index)
    for c in NAMES:
        out[f"raw_{c}"] = raw[c]
        out[f"p_{c}"] = pct[c]
    return out


def quintile(p):
    """排名百分位 → 五等分組別 0 ～ 4（固定門檻 20 / 40 / 60 / 80）；不可用 = -1。"""
    p = np.asarray(p, dtype=float)
    q = np.where(np.isfinite(p), np.clip(np.floor(p * 5), 0, 4), -1)
    return q.astype(int)
