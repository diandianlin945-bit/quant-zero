"""第一批 12 個家族的指標（站 3）。每個函式：(Panel, L_days) → (T, C) 分數表，第 k 列只用到第 k 根（含）為止的資料。
分數越高 = 越想做多（方向已依 families.yaml 的 direction 寫進正負號）。
滾動計算一律用 pandas 由前往後算，截斷尾端不會改變前面的值（截斷測試要求逐位相同）。"""
import numpy as np
import pandas as pd

BARS_PER_DAY = 3


def _df(a):
    return pd.DataFrame(a)


def _ret_bars(P, n):
    c = P.f["close"]
    return _df(c).div(_df(c).shift(n)).sub(1.0).values


def _logret1(P):
    c = P.f["close"]
    with np.errstate(all="ignore"):
        return np.log(c[1:] / c[:-1])


def _r1(P):
    out = np.full_like(P.f["close"], np.nan)
    out[1:] = _logret1(P)
    return out


def _roll_mean(a, n, minp=None):
    return _df(a).rolling(n, min_periods=minp or n).mean().values


def short_reversal(P, L_days):
    return -_ret_bars(P, L_days * BARS_PER_DAY)


def momentum(P, L_days):
    return _ret_bars(P, L_days * BARS_PER_DAY)


def funding_carry(P, L_days):
    f = np.where(np.isfinite(P.f["close"]), P.f["fund"], np.nan)
    return -_df(f).rolling(L_days * BARS_PER_DAY, min_periods=L_days * BARS_PER_DAY).sum().values


def _xs_rank(a):
    return _df(a).rank(axis=1, pct=True).values


def oi_surge_flat(P, L_days):
    n = L_days * BARS_PER_DAY
    oi = P.f["oi"]
    with np.errstate(all="ignore"):
        doi = np.log(_df(oi).div(_df(oi).shift(n)).values)
    absr = np.abs(_ret_bars(P, n))
    crowd = _xs_rank(doi) - _xs_rank(absr)
    return -crowd


def volume_shock(P, L_days):
    n = L_days * BARS_PER_DAY
    qv = P.f["qv"]
    recent = _roll_mean(qv, n)
    base = _df(qv).shift(n).rolling(30 * BARS_PER_DAY, min_periods=27 * BARS_PER_DAY).mean().values
    with np.errstate(all="ignore"):
        shock = np.log(recent / base)
    return shock * np.sign(_ret_bars(P, n))


def premium(P, L_days):
    with np.errstate(all="ignore"):
        prem = P.f["close"] / P.f["spot"] - 1.0           # 只有每天 00:00 那一列有值
    d = _df(prem)
    # 在每天的那一列上取過去 L 個日值的平均；其他列沿用最近一次（但決定只在每天 00:00 做）
    daily = d.where(d.notna())
    m = daily.rolling(L_days * BARS_PER_DAY, min_periods=1).mean()
    cnt = daily.notna().rolling(L_days * BARS_PER_DAY, min_periods=1).sum()
    return (-m.where(cnt >= L_days)).values


def taker_imbalance(P, L_days):
    n = L_days * BARS_PER_DAY
    tb = _df(P.f["tbq"]).rolling(n, min_periods=n).sum()
    qv = _df(P.f["qv"]).rolling(n, min_periods=n).sum()
    with np.errstate(all="ignore"):
        return (tb / qv).values - 0.5


def low_vol(P, L_days):
    n = L_days * BARS_PER_DAY
    return -_df(_r1(P)).rolling(n, min_periods=n - 1).std().values


def btc_beta(P, L_days):
    """日報酬（以 00:00 UTC 為界的 3 根合計）對 BTC 的 beta；每列用最近 L 個日值。"""
    r = _df(_r1(P))
    rd = r.rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum()
    j = P.syms.index("BTCUSDT")
    # 只取「收盤在 00:00」的列（第 k 根開盤 16:00）當日值
    is_day = ((P.b % 86_400_000) == 16 * 3_600_000)
    rd = rd.where(pd.Series(is_day, index=rd.index), axis=0)
    x = rd[j]
    w = L_days * BARS_PER_DAY
    mp = int(L_days * 0.9)
    X = pd.DataFrame(np.repeat(x.values[:, None], rd.shape[1], axis=1), index=rd.index, columns=rd.columns)
    both = rd.notna() & X.notna()
    yy, xx = rd.where(both), X.where(both)
    roll = lambda d: d.rolling(w, min_periods=mp).mean()
    cov = roll(yy * xx) - roll(yy) * roll(xx)
    var = roll(xx * xx) - roll(xx) ** 2
    out = (cov / var).values
    return -out


def near_high(P, L_days):
    n = L_days * BARS_PER_DAY
    hi = _df(P.f["high"]).rolling(n, min_periods=n).max().values
    with np.errstate(all="ignore"):
        return P.f["close"] / hi


def illiquidity(P, L_days):
    n = L_days * BARS_PER_DAY
    with np.errstate(all="ignore"):
        ill = np.abs(_r1(P)) / P.f["qv"]
    ill = np.where(np.isfinite(ill), ill, np.nan)
    return _df(ill).rolling(n, min_periods=n - 1).mean().values * 1e9


def session_seasonality(P, L_days):
    """第 k 列：預測第 k+1 根（下一個時段）；用過去 L 天同一時段（第 k+1−3j 根，j=1..L）的報酬平均。"""
    r = P.f["close"] / P.f["open"] - 1.0
    d = _df(r)
    acc = None
    cnt = None
    for j in range(1, L_days + 1):
        sh = d.shift(3 * j - 1)
        acc = sh.fillna(0.0) if acc is None else acc + sh.fillna(0.0)
        cnt = sh.notna().astype(float) if cnt is None else cnt + sh.notna()
    return (acc / cnt).where(cnt >= int(L_days * 0.9)).values


def leaky_future(P, L_days=1):
    """驗收第 4 項專用的「偷看未來」假候選：用下一根的報酬當分數。正式家族清單裡沒有它。"""
    o = P.f["open"]
    nxt = np.full_like(o, np.nan)
    nxt[:-2] = o[2:] / o[1:-1] - 1.0
    return nxt


def listing_age(P, L_days=0):
    """上架天數（第 k 根收盤時點 − 第一根日 K 線日期）的對數；越老分數越高。只用上架日，上架日之前是空值。"""
    t_day = (P.b + 8 * 3_600_000) / 86_400_000.0
    age = t_day[:, None] - P.first_day[None, :]
    with np.errstate(all="ignore"):
        out = np.where(age > 0, np.log(age), np.nan)
    return np.where(np.isfinite(P.f["close"]), out, np.nan)


def funding_extreme(P, L_days):
    """最近一根的資金費率相對自己過去 L 天（不含這一根）的標準分數；方向：偏高的做空。"""
    f = np.where(np.isfinite(P.f["close"]), P.f["fund"], np.nan)
    d = _df(f)
    n = L_days * BARS_PER_DAY
    past = d.shift(1).rolling(n, min_periods=int(n * 0.9))
    with np.errstate(all="ignore"):
        z = (d - past.mean()) / past.std()
    z = z.where(past.std() > 1e-12)
    return -z.values


FUNCS = {f.__name__: f for f in (short_reversal, momentum, funding_carry, oi_surge_flat, volume_shock, premium,
                                 taker_imbalance, low_vol, btc_beta, near_high, illiquidity, session_seasonality,
                                 listing_age, funding_extreme, leaky_future)}
