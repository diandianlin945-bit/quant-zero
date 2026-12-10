"""滾動視窗（地基 v1.1，規格 2.3）：視窗內可用資料 ≥ 99% 即可計算；不足才是「不可用」。缺的資料不補、不內插。
標準化用的 180 天排名視窗另外維持 ≥ 90%（由各實驗的特徵程式設定）。"""
import numpy as np
import pandas as pd

MIN_FRAC = 0.99


def min_obs(window: int, frac: float = MIN_FRAC) -> int:
    return int(np.ceil(frac * window - 1e-9))


def rmean(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=min_obs(w)).mean()


def rsum(s: pd.Series, w: int) -> pd.Series:
    """視窗合計。有少量缺漏時，以「可用資料的平均 × 視窗長度」計，避免缺漏把合計拉低。"""
    return rmean(s, w) * w


def rstd(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=min_obs(w)).std()
