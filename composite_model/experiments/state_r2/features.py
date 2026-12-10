"""第 2 輪特徵（規格 3.3）。F1 = 第 1 輪的五個特徵（定義不變）；F2 = F1 + 兩個主動買賣量差。
每小時收盤後計算，只用可得資料。滾動視窗依地基 v1.1：可用資料 ≥ 99% 才計算；標準化的 180 天視窗 ≥ 90%。"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from cm import rolling as RW
from experiments.state_r1_v2.features import hourly_grid

F1 = ["trend", "vol24", "volchg", "fund", "volheat"]
F2 = F1 + ["tbi24", "tbi72"]
SETS = {"F1": F1, "F2": F2}
SIGNAL_HOURS = [72, 168, 720]


def zcols(fset):
    return [f"z_{c}" for c in SETS[fset]]


def build_features(klines: pd.DataFrame, funding: pd.DataFrame, fc: dict) -> pd.DataFrame:
    g = hourly_grid(klines)
    have = g["close"].notna().values                      # 當下這根 K 線不在 → 當下所有特徵不可用
    lc = np.log(g["close"].astype(float))
    lr = lc.diff()
    T, S, L = fc["trend_hours"], fc["short_hours"], fc["long_hours"]
    raw = pd.DataFrame(index=g.index)
    sd_s, sd_l = RW.rstd(lr, S), RW.rstd(lr, L)
    raw["trend"] = (lc - lc.shift(T)) / (RW.rstd(lr, T) * np.sqrt(T))
    raw["vol24"] = sd_s
    raw["volchg"] = sd_s / sd_l
    f = funding.sort_values("available_time_ms")
    fm = f["funding_rate"].rolling(fc["funding_count"], min_periods=fc["funding_count"]).mean()
    j = np.searchsorted(f["available_time_ms"].values, g.index.values, side="right") - 1
    raw["fund"] = np.where(j >= 0, fm.values[np.clip(j, 0, None)], np.nan) if len(f) else np.nan
    vol = g["volume"].astype(float)
    raw["volheat"] = RW.rmean(vol, S) / RW.rmean(vol, L)
    imb = 2 * g["taker_buy_volume"].astype(float) - vol   # 主動買入量 − 主動賣出量
    for h in fc["tbi_hours"]:
        raw[f"tbi{h}"] = RW.rmean(imb, h) / RW.rmean(vol, h)
    raw["abs_trend"] = raw["trend"].abs()
    raw["vol720"] = sd_l
    raw[~have] = np.nan

    W, M = fc["rank_hours"], int(round(fc["rank_min_frac"] * fc["rank_hours"]))
    roll = raw.rolling(W, min_periods=M)
    pct = (roll.rank() - 0.5) / roll.count()
    out = pd.DataFrame(index=g.index)
    for c in F2:
        out[f"raw_{c}"] = raw[c]
        out[f"z_{c}"] = pd.Series(norm.ppf(pct[c].values), index=g.index).clip(-fc["z_clip"], fc["z_clip"])
    out["p_abs_trend"] = pct["abs_trend"]
    out["p_vol24"] = pct["vol24"]
    out["vol720"] = raw["vol720"]                         # 乙一用：過去 30 天實現波動
    for h in SIGNAL_HOURS:
        out[f"ret{h}"] = (lc - lc.shift(h)).where(have)   # 慢速趨勢用
    return out
