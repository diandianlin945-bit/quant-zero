"""五個特徵（規格 2.3）＋ 打法用的過去報酬。每小時收盤後計算，只用可得資料。
缺資料不補：K 線先排到完整的每小時格子上，缺的那格是空值；視窗內只要有空值，該特徵就是「不可用」。"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from cm.timeutil import HOUR_MS, KLINE_BUFFER_MS

FEATS = ["trend", "vol24", "volchg", "fund", "volheat"]
Z = [f"z_{f}" for f in FEATS]
SIGNAL_HOURS = [6, 24, 72, 168]


def hourly_grid(klines: pd.DataFrame) -> pd.DataFrame:
    """以決定時點 t（= 收盤 + 5 秒）為索引的完整每小時表；缺的 K 線留空。"""
    k = klines.set_index("open_time_ms")
    grid = np.arange(k.index.min(), k.index.max() + HOUR_MS, HOUR_MS)
    k = k.reindex(grid)
    k.index = grid + HOUR_MS + KLINE_BUFFER_MS
    k.index.name = "t"
    return k


def build_features(klines: pd.DataFrame, funding: pd.DataFrame, fc: dict) -> pd.DataFrame:
    g = hourly_grid(klines)
    lc = np.log(g["close"])
    lr = lc.diff()
    T, S, L = fc["trend_hours"], fc["short_hours"], fc["long_hours"]
    raw = pd.DataFrame(index=g.index)
    sd_t = lr.rolling(T, min_periods=T).std()
    sd_s = lr.rolling(S, min_periods=S).std()
    sd_l = lr.rolling(L, min_periods=L).std()
    raw["trend"] = lr.rolling(T, min_periods=T).sum() / (sd_t * np.sqrt(T))
    raw["vol24"] = sd_s
    raw["volchg"] = sd_s / sd_l
    # 資金費率水位：最近 21 次「已結算（可得時間 <= t）」的平均；兩次結算之間沿用
    f = funding.sort_values("available_time_ms")
    fm = f["funding_rate"].rolling(fc["funding_count"], min_periods=fc["funding_count"]).mean()
    j = np.searchsorted(f["available_time_ms"].values, g.index.values, side="right") - 1
    raw["fund"] = np.where(j >= 0, fm.values[np.clip(j, 0, None)], np.nan) if len(f) else np.nan
    vol = g["volume"]
    raw["volheat"] = vol.rolling(S, min_periods=S).sum() / (vol.rolling(L, min_periods=L).sum() / (L / S))
    raw["abs_trend"] = raw["trend"].abs()

    W, M = fc["rank_hours"], int(round(fc["rank_min_frac"] * fc["rank_hours"]))
    roll = raw.rolling(W, min_periods=M)
    pct = (roll.rank() - 0.5) / roll.count()          # 在過去 180 天中的排名百分位（0~1）
    out = pd.DataFrame(index=g.index)
    for c in FEATS:
        out[f"raw_{c}"] = raw[c]
        out[f"z_{c}"] = pd.Series(norm.ppf(pct[c].values), index=g.index).clip(-fc["z_clip"], fc["z_clip"])
    out["p_abs_trend"] = pct["abs_trend"]             # 選項 1 用
    out["p_vol24"] = pct["vol24"]
    for h in SIGNAL_HOURS:
        out[f"ret{h}"] = lc - lc.shift(h)             # 打法用：過去 h 小時對數報酬
    return out


def strategy_position(ret: pd.Series, kind: str) -> pd.Series:
    """追趨勢：過去報酬為正做多、為負做空；逆勢相反。報酬剛好為 0 → 維持原方向；不可用 → 空手。"""
    s = np.sign(ret)
    s = s.where(s != 0).ffill()
    s = s.where(ret.notna(), 0.0).fillna(0.0)
    return s if kind == "trend" else -s
