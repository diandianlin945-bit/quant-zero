"""五個特徵（規格第 3 節）。全部只用當下以前的資料；標準化 = 過去 180 天滾動分位數。"""
import numpy as np
import pandas as pd

from config import W_TREND, W_SHORT, W_LONG, W_FUND, W_RANK


def build_features(d):
    """d：data.load() 的輸出。回傳 (raw, z, sig)
    raw：原始特徵值；z：過去 180 天滾動分位數（0~1）；sig：打法用的過去 72 / 24 小時報酬。"""
    lr = d["logret"]
    sq = lr ** 2
    r72 = lr.rolling(W_TREND).sum()
    r24 = lr.rolling(W_SHORT).sum()

    raw = pd.DataFrame(index=d.index)
    # 1 趨勢強度：過去 72 小時報酬 ÷ 過去 72 小時實現波動
    raw["trend"] = r72 / np.sqrt(sq.rolling(W_TREND).sum())
    # 2 短波動：過去 24 小時實現波動（每小時均方根）
    raw["vol24"] = np.sqrt(sq.rolling(W_SHORT).mean())
    # 3 波動變化：過去 24 小時波動 ÷ 過去 30 天波動（同為每小時均方根）
    raw["volchg"] = raw["vol24"] / np.sqrt(sq.rolling(W_LONG).mean())
    # 4 資金費率水位：過去 7 天內已結算資金費率的平均（正常為 21 筆）
    raw["fund7"] = d["fund_print"].rolling(W_FUND, min_periods=20).mean()
    # 5 成交量熱度：過去 24 小時成交量 ÷ 過去 30 天的日均成交量
    raw["volheat"] = d["volume"].rolling(W_SHORT).sum() / (d["volume"].rolling(W_LONG).sum() / 30.0)
    # 選項 1 專用：趨勢強度的絕對值
    raw["abs_trend"] = raw["trend"].abs()

    z = raw.rolling(W_RANK, min_periods=W_RANK).rank(pct=True)
    sig = pd.DataFrame({"r72": r72, "r24": r24})
    return raw, z, sig
