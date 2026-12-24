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


# ---------------- 第三批（事前登記 2026-12-13，設定/families_batch3.yaml） ----------------
def _book_imbalance(P, L_days, col):
    """過去 L 天（L×3 根 8 小時 K 線）每 30 秒快照的掛單失衡平均（依快照數加權 = 所有快照的平均）。
    imb = (買單名目 − 賣單名目) ÷ (兩者和)，買單/賣單 = 現價下方/上方 p% 內的累計掛單名目。
    每根 K 線的值只用該根開盤到收盤前的快照；少於 L×3−1 根有資料時為空值。"""
    n = L_days * BARS_PER_DAY
    w = P.f["nsnap"]
    x = P.f[col]
    ok = np.isfinite(x) & (w > 0)
    num = _df(np.where(ok, x * w, 0.0)).rolling(n, min_periods=1).sum().values
    den = _df(np.where(ok, w, 0.0)).rolling(n, min_periods=1).sum().values
    cnt = _df(ok.astype(float)).rolling(n, min_periods=1).sum().values
    with np.errstate(all="ignore"):
        out = num / den
    out = np.where((cnt >= max(1, n - 1)) & (den > 0), out, np.nan)
    return np.where(np.isfinite(P.f["close"]), out, np.nan)


def book_imbalance_1(P, L_days):
    return _book_imbalance(P, L_days, "imb1")


def book_imbalance_5(P, L_days):
    return _book_imbalance(P, L_days, "imb5")


def spot_share_change(P, L_days):
    """現貨成交額 ÷（現貨＋合約成交額）的日值，過去 L 天平均 − 過去 30 天平均；上升最多的做多。
    日值只放在每天最後一根 8 小時 K 線（開盤 16:00，與現貨收盤價同一規則）；合約成交額 = 同一天 3 根的合計。
    沒有現貨市場的幣是空值（不參與）。L 天平均要 ≥ L 個日值、30 天平均要 ≥ 27 個日值。"""
    fq = _df(P.f["qv"]).rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum().values
    sq = P.f["spot_qv"]
    is_day = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    with np.errstate(all="ignore"):
        sh = sq / (sq + fq)
    sh = np.where(is_day & np.isfinite(sh) & (sq + fq > 0), sh, np.nan)
    d = _df(sh)
    def m(days, minc):
        mm = d.rolling(days * BARS_PER_DAY, min_periods=1).mean()
        cc = d.notna().rolling(days * BARS_PER_DAY, min_periods=1).sum()
        return mm.where(cc >= minc)
    out = (m(L_days, L_days) - m(30, 27)).values
    return np.where(is_day & np.isfinite(P.f["close"]), out, np.nan)


FUNCS.update({f.__name__: f for f in (book_imbalance_1, book_imbalance_5, spot_share_change)})


# ---------------- 第四批（事前登記 2026-12-13，設定/families_batch4.yaml） ----------------
def _daily_rows(P):
    return ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]


def _spot_taker_share(P, L_days):
    """過去 L 個日值的（現貨主動買入額合計 ÷ 現貨成交額合計）；日值放在每天最後一根，要有 L 個日值。"""
    isd = _daily_rows(P)
    sq = np.where(isd & np.isfinite(P.f["spot_qv"]) & (P.f["spot_qv"] > 0), P.f["spot_qv"], np.nan)
    st = np.where(np.isfinite(sq), P.f["spot_tbq"], np.nan)
    n = L_days * BARS_PER_DAY
    num = _df(st).rolling(n, min_periods=1).sum()
    den = _df(sq).rolling(n, min_periods=1).sum()
    cnt = _df(sq).notna().rolling(n, min_periods=1).sum()
    with np.errstate(all="ignore"):
        out = (num / den).where((cnt >= L_days) & (den > 0)).values
    return np.where(isd & np.isfinite(P.f["close"]), out, np.nan), isd


def spot_taker_imbalance(P, L_days):
    s, _ = _spot_taker_share(P, L_days)
    return s - 0.5


def spot_perp_taker_gap(P, L_days):
    """現貨主動買入佔比 − 合約主動買入佔比，同一批日子：合約端用與現貨日值同樣的那幾天（每天 3 根合計）。"""
    s, isd = _spot_taker_share(P, L_days)
    tb = _df(P.f["tbq"]).rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum().values
    qv = _df(P.f["qv"]).rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum().values
    has = isd & np.isfinite(P.f["spot_qv"]) & (P.f["spot_qv"] > 0) & np.isfinite(tb) & np.isfinite(qv) & (qv > 0)
    n = L_days * BARS_PER_DAY
    num = _df(np.where(has, tb, np.nan)).rolling(n, min_periods=1).sum()
    den = _df(np.where(has, qv, np.nan)).rolling(n, min_periods=1).sum()
    cnt = _df(np.where(has, 1.0, np.nan)).rolling(n, min_periods=1).count()
    with np.errstate(all="ignore"):
        f = (num / den).where((cnt >= L_days) & (den > 0)).values
    return s - f


FUNCS.update({f.__name__: f for f in (spot_taker_imbalance, spot_perp_taker_gap)})


# ---------------- 第五批（事前登記 2026-12-13，事前登記_第五批_合成.md） ----------------
COMPOSITE_GROUPS = {
    "price": [("short_reversal", 2), ("momentum", 14), ("volume_shock", 3), ("low_vol", 14), ("btc_beta", 60),
              ("near_high", 60), ("illiquidity", 30), ("listing_age", 0)],
    "nonprice": [("funding_carry", 3), ("oi_surge_flat", 3), ("premium", 3), ("taker_imbalance", 3), ("funding_extreme", 30),
                 ("book_imbalance_1", 3), ("book_imbalance_5", 3), ("spot_share_change", 7), ("spot_taker_imbalance", 3),
                 ("spot_perp_taker_gap", 3)],
}
COMPOSITE_GROUPS["all"] = COMPOSITE_GROUPS["price"] + COMPOSITE_GROUPS["nonprice"]


def _composite(P, members):
    """每天 00:00 UTC（開盤 16:00 那根收盤）：各家族分數在當月交易宇宙內轉成 0～1 排名，等權平均；可用家族數 < 一半的幣為空值。
    交易宇宙用與工廠相同的規則、只用當時可得的日 K 線（截斷後重算結果相同）。"""
    import yaml
    from af.data import ROOT, month_starts, fmt, BAR_MS
    from af.universe import monthly_universe
    cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
    months = month_starts("2021-07-01", fmt(P.b[-1] + BAR_MS, "%Y-%m-%d"))
    U, _, _ = monthly_universe(P, months, cfg["universe"], cfg["costs"]["slippage_tiers"])
    rows = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    acc = np.zeros(P.f["close"].shape)
    cnt = np.zeros(P.f["close"].shape)
    for fn, L in members:
        s = FUNCS[fn](P, L)
        s = np.where(U & rows & np.isfinite(s), s, np.nan)
        r = _df(s).rank(axis=1, pct=True).values
        ok = np.isfinite(r)
        acc += np.where(ok, r, 0.0)
        cnt += ok
    need = int(np.ceil(len(members) / 2))
    with np.errstate(all="ignore"):
        out = acc / cnt
    return np.where((cnt >= need) & rows & np.isfinite(P.f["close"]), out, np.nan)


def composite_price(P, L_days=0):
    return _composite(P, COMPOSITE_GROUPS["price"])


def composite_nonprice(P, L_days=0):
    return _composite(P, COMPOSITE_GROUPS["nonprice"])


def composite_all(P, L_days=0):
    return _composite(P, COMPOSITE_GROUPS["all"])


FUNCS.update({f.__name__: f for f in (composite_price, composite_nonprice, composite_all)})


# ---------------- 第七批（事前登記 2026-12-13，事前登記_第七批_鏈上基本面.md） ----------------
def tvl_vs_price(P, L_days):
    """每天那一列：ln(TVL_t / TVL_{t−L 天}) − ln(收盤_t / 收盤_{t−L 天})；TVL 已延後一天放置。"""
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    n = L_days * BARS_PER_DAY
    tv = np.where(isd & (P.f["tvl"] > 0), P.f["tvl"], np.nan)
    with np.errstate(all="ignore"):
        dt = np.log(_df(tv) / _df(tv).shift(n)).values
        dp = np.log(_df(P.f["close"]) / _df(P.f["close"]).shift(n)).values
    out = dt - dp
    return np.where(isd & np.isfinite(out) & np.isfinite(P.f["close"]), out, np.nan)


def fees_growth(P, L_days):
    """每天那一列：ln(最近 L 個日值手續費合計 ÷ 前 L 個日值合計)，兩段都要滿 L 個日值且 > 0。"""
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    n = L_days * BARS_PER_DAY
    fe = np.where(isd & np.isfinite(P.f["fees"]) & (P.f["fees"] >= 0), P.f["fees"], np.nan)
    d = _df(fe)
    s1 = d.rolling(n, min_periods=1).sum(); c1 = d.notna().rolling(n, min_periods=1).sum()
    s0 = s1.shift(n); c0 = c1.shift(n)
    with np.errstate(all="ignore"):
        out = np.log(s1 / s0).where((c1 >= L_days) & (c0 >= L_days) & (s1 > 0) & (s0 > 0)).values
    return np.where(isd & np.isfinite(out) & np.isfinite(P.f["close"]), out, np.nan)


FUNCS.update({f.__name__: f for f in (tvl_vs_price, fees_growth)})


# ---------------- 第八批（事前登記 2026-12-13，事前登記_第八批_大單流向.md） ----------------
def _taker_ratio(P, L_days, b, s_):
    n = L_days * BARS_PER_DAY
    B = _df(P.f[b]).rolling(n, min_periods=n).sum()
    S = _df(P.f[s_]).rolling(n, min_periods=n).sum()
    with np.errstate(all="ignore"):
        out = ((B - S) / (B + S)).where(B + S > 0).values
    return np.where(np.isfinite(P.f["close"]), out, np.nan)


def large_taker_imbalance(P, L_days):
    """過去 L 天（L×3 根都要有資料）大單（主動買 − 主動賣）÷（兩者和）。"""
    return _taker_ratio(P, L_days, "lg_lb", "lg_ls")


def large_minus_all_taker(P, L_days):
    """大單的比例 − 同期全部成交（逐筆資料算的）的同一個比例。"""
    return _taker_ratio(P, L_days, "lg_lb", "lg_ls") - _taker_ratio(P, L_days, "lg_ab", "lg_as")


FUNCS.update({f.__name__: f for f in (large_taker_imbalance, large_minus_all_taker)})


# ---------------- 第十一批（事前登記 2026-12-17，事前登記_第十一批_槓桿與交易結構.md） ----------------
def _live(P, out):
    return np.where(np.isfinite(P.f["close"]) & np.isfinite(out), out, np.nan)


def crowded_leverage(P, L_days):
    n = L_days * BARS_PER_DAY
    f = np.where(np.isfinite(P.f["close"]), P.f["fund"], np.nan)
    fs = _df(f).rolling(n, min_periods=n).sum().values
    oi = np.where(P.f["oi"] > 0, P.f["oi"], np.nan)
    with np.errstate(all="ignore"):
        doi = np.log(_df(oi) / _df(oi).shift(n)).values
    both = np.isfinite(fs) & np.isfinite(doi)
    s = _xs_rank(np.where(both, fs, np.nan)) + _xs_rank(np.where(both, doi, np.nan))
    return _live(P, -s)


def churn_ratio(P, L_days):
    n = L_days * BARS_PER_DAY
    qv = _df(P.f["qv"]).rolling(n, min_periods=n - 1).mean().values * BARS_PER_DAY
    oin = np.where(P.f["oi"] > 0, P.f["oi"] * P.f["close"], np.nan)
    on = _df(oin).rolling(n, min_periods=n - 1).mean().values
    with np.errstate(all="ignore"):
        out = np.log(qv / on)
    return _live(P, -out)


def trade_size_change(P, L_days):
    n = L_days * BARS_PER_DAY
    m = 30 * BARS_PER_DAY
    qv = _df(np.where(P.f["n"] > 0, P.f["qv"], np.nan))
    nn = _df(np.where(P.f["n"] > 0, P.f["n"], np.nan))
    r1 = qv.rolling(n, min_periods=n).sum() / nn.rolling(n, min_periods=n).sum()
    r0 = qv.shift(n).rolling(m, min_periods=int(m * 0.9)).sum() / nn.shift(n).rolling(m, min_periods=int(m * 0.9)).sum()
    with np.errstate(all="ignore"):
        out = np.log(r1 / r0).values
    return _live(P, out)


def max_lottery(P, L_days):
    rd = _df(_r1(P)).rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum()
    n = L_days * BARS_PER_DAY
    return _live(P, -rd.rolling(n, min_periods=n - 3).max().values)


def skip_momentum(P, L_days):
    c = _df(P.f["close"])
    return _live(P, (c.shift(7 * BARS_PER_DAY) / c.shift(L_days * BARS_PER_DAY) - 1.0).values)


def basis_change(P, L_days):
    with np.errstate(all="ignore"):
        prem = P.f["close"] / P.f["spot"] - 1.0       # 只有每天 00:00 那一列有值
    d = _df(prem)
    return _live(P, -(d - d.shift(L_days * BARS_PER_DAY)).values)


def return_skew(P, L_days):
    n = L_days * BARS_PER_DAY
    return _live(P, -_df(_r1(P)).rolling(n, min_periods=n - 3).skew().values)


FUNCS.update({f.__name__: f for f in (crowded_leverage, churn_ratio, trade_size_change, max_lottery, skip_momentum,
                                      basis_change, return_skew)})


# ---------------- 第十二批（事前登記 2026-12-17，事前登記_第十二批_籌碼稀釋與持倉結構.md） ----------------
def supply_dilution(P, L_days):
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    su = np.where(isd & (P.f["supply"] > 0), P.f["supply"], np.nan) if "supply" in P.f else np.full(P.f["close"].shape, np.nan)
    d = _df(su)
    with np.errstate(all="ignore"):
        ch = np.log(d / d.shift(BARS_PER_DAY))
    bad = (ch > np.log(1.5)) | (ch < np.log(2 / 3))                     # 單日 >50% 或 <−33% 視為資料錯誤
    d = d.where(~bad)
    with np.errstate(all="ignore"):
        out = np.log(d / d.shift(L_days * BARS_PER_DAY)).values
    return _live(P, -out)


def oi_backed_trend(P, L_days):
    n = L_days * BARS_PER_DAY
    oi = np.where(P.f["oi"] > 0, P.f["oi"], np.nan)
    with np.errstate(all="ignore"):
        doi = np.log(_df(oi) / _df(oi).shift(n)).values
    r = _ret_bars(P, n)
    out = np.where(np.isfinite(doi), r * np.sign(doi), np.nan)
    return _live(P, out)


def attention_spike(P, L_days):
    qv = _df(P.f["qv"])
    a = qv.rolling(L_days * BARS_PER_DAY, min_periods=L_days * BARS_PER_DAY - 1).mean()
    b = qv.rolling(180 * BARS_PER_DAY, min_periods=162 * BARS_PER_DAY).mean()
    with np.errstate(all="ignore"):
        return _live(P, -np.log(a / b).values)


def funding_vol(P, L_days):
    n = L_days * BARS_PER_DAY
    f = np.where(np.isfinite(P.f["close"]), P.f["fund"], np.nan)
    return _live(P, -_df(f).rolling(n, min_periods=int(n * 0.9)).std().values)


FUNCS.update({f.__name__: f for f in (supply_dilution, oi_backed_trend, attention_spike, funding_vol)})


# ---------------- 第十三批（事前登記 2026-12-17，事前登記_第十三批_公鏈資金流.md） ----------------
def _chain_growth(P, L_days, col, level):
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    n = L_days * BARS_PER_DAY
    x = P.f.get(col)
    if x is None:
        return np.full(P.f["close"].shape, np.nan)
    x = np.where(isd & np.isfinite(x) & (x > 0), x, np.nan)
    d = _df(x)
    with np.errstate(all="ignore"):
        if level:
            out = np.log(d / d.shift(n)).values
        else:
            s1 = d.rolling(n, min_periods=1).sum(); c1 = d.notna().rolling(n, min_periods=1).sum()
            s0 = s1.shift(n); c0 = c1.shift(n)
            out = np.log(s1 / s0).where((c1 >= L_days) & (c0 >= L_days)).values
    return _live(P, np.where(isd, out, np.nan))


def chain_stable_inflow(P, L_days):
    return _chain_growth(P, L_days, "ch_stable", True)


def chain_dex_growth(P, L_days):
    return _chain_growth(P, L_days, "ch_dexvol", False)


def chain_fees_growth(P, L_days):
    return _chain_growth(P, L_days, "ch_fees", False)


FUNCS.update({f.__name__: f for f in (chain_stable_inflow, chain_dex_growth, chain_fees_growth)})


# ---------------- 第十六批（事前登記 2026-12-17，事前登記_第十六批_交易時段結構.md） ----------------
def _session_rows(P, hour):
    return ((P.b % 86_400_000) == hour * 3_600_000)


def _per_day(P, x, hour):
    """把開盤在 hour 點的那根 K 線的值搬到同一天收盤 00:00 的決定列（開盤 16:00 那根）上；其他列為空。"""
    rows = _session_rows(P, hour)
    out = np.full(x.shape, np.nan)
    shift = (16 - hour) // 8
    idx = np.where(rows)[0]
    tgt = idx + shift
    ok = tgt < len(P.b)
    out[tgt[ok]] = x[idx[ok]]
    return out


def asia_volume_share(P, L_days):
    qv = P.f["qv"]
    a = _per_day(P, qv, 0); e = _per_day(P, qv, 8); u = _per_day(P, qv, 16)
    with np.errstate(all="ignore"):
        sh = a / (a + e + u)
    d = _df(np.where(np.isfinite(sh), sh, np.nan))
    m = lambda days, minc: d.rolling(days * BARS_PER_DAY, min_periods=1).mean().where(d.notna().rolling(days * BARS_PER_DAY, min_periods=1).sum() >= minc)
    return _live(P, -(m(L_days, L_days) - m(60, 54)).values)


def session_taker_gap(P, L_days):
    n = L_days * BARS_PER_DAY
    tb, qv = P.f["tbq"], P.f["qv"]
    roll = lambda x: _df(x).rolling(n, min_periods=1).sum().values
    cnt = lambda x: _df(np.isfinite(x).astype(float)).rolling(n, min_periods=1).sum().values
    ta, qa = _per_day(P, tb, 0), _per_day(P, qv, 0)
    tw = np.nansum([_per_day(P, tb, 8), _per_day(P, tb, 16)], axis=0); qw = np.nansum([_per_day(P, qv, 8), _per_day(P, qv, 16)], axis=0)
    has = np.isfinite(ta) & np.isfinite(qa) & (qa > 0) & (qw > 0)
    ta, qa = np.where(has, ta, np.nan), np.where(has, qa, np.nan)
    tw, qw = np.where(has, tw, np.nan), np.where(has, qw, np.nan)
    with np.errstate(all="ignore"):
        out = roll(tw) / roll(qw) - roll(ta) / roll(qa)
    return _live(P, np.where(cnt(qa) >= L_days, out, np.nan))


def asia_return_share(P, L_days):
    with np.errstate(all="ignore"):
        r = np.log(P.f["close"] / P.f["open"])
    a = _per_day(P, r, 0); o = _per_day(P, r, 8) + _per_day(P, r, 16)
    n = L_days * BARS_PER_DAY
    da, do = _df(a), _df(o)
    c = da.notna().rolling(n, min_periods=1).sum()
    out = (da.rolling(n, min_periods=1).sum() - do.rolling(n, min_periods=1).sum()).where(c >= int(L_days * 0.9)).values
    return _live(P, -out)


FUNCS.update({f.__name__: f for f in (asia_volume_share, session_taker_gap, asia_return_share)})


def asia_return_rev(P, L_days):
    """第十六批補登記 S03R：S03 取負（只以 2022 當正式考試）。"""
    return -asia_return_share(P, L_days)


FUNCS["asia_return_rev"] = asia_return_rev


# ---------------- 第二十一批（事前登記 2026-12-17，事前登記_第二十一批_槓桿對市值.md） ----------------
def _mcap(P):
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    su = np.where(isd & (P.f.get("supply", np.full(P.f["close"].shape, np.nan)) > 0), P.f.get("supply"), np.nan)
    su = _df(su).ffill(limit=2).values                     # 只在每天那一列有值；同一天其他列不用
    return su * P.f["close"]


def oi_to_mcap(P, L_days):
    n = L_days * BARS_PER_DAY
    with np.errstate(all="ignore"):
        x = np.where(P.f["oi"] > 0, P.f["oi"] * P.f["close"], np.nan) / _mcap(P)
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    x = np.where(isd, x, np.nan)
    d = _df(x); out = d.rolling(n, min_periods=1).mean().where(d.notna().rolling(n, min_periods=1).sum() >= L_days).values
    return _live(P, np.where(isd, -out, np.nan))


def perpvol_to_mcap(P, L_days):
    n = L_days * BARS_PER_DAY
    qd = _df(P.f["qv"]).rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum().values
    with np.errstate(all="ignore"):
        x = qd / _mcap(P)
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    x = np.where(isd, x, np.nan)
    d = _df(x); out = d.rolling(n, min_periods=1).mean().where(d.notna().rolling(n, min_periods=1).sum() >= L_days).values
    return _live(P, np.where(isd, -out, np.nan))


FUNCS.update({f.__name__: f for f in (oi_to_mcap, perpvol_to_mcap)})


# ---------------- 第二十二批（事前登記 2026-12-17，事前登記_第二十二批_持有者收入.md） ----------------
def holders_rev_growth(P, L_days):
    return _chain_growth(P, L_days, "ho_hrev", False)


def holders_share_change(P, L_days):
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    n = L_days * BARS_PER_DAY
    if "ho_hrev" not in P.f:
        return np.full(P.f["close"].shape, np.nan)
    h = _df(np.where(isd & np.isfinite(P.f["ho_hrev"]), P.f["ho_hrev"], np.nan))
    f = _df(np.where(isd & np.isfinite(P.f["ho_fees"]) & (P.f["ho_fees"] > 0), P.f["ho_fees"], np.nan))
    h1, f1 = h.rolling(n, min_periods=1).sum(), f.rolling(n, min_periods=1).sum()
    c1 = (h.notna() & f.notna()).rolling(n, min_periods=1).sum()
    with np.errstate(all="ignore"):
        r1 = (h1 / f1).where((c1 >= L_days) & (f1 > 0))
        out = (r1 - r1.shift(n)).values
    return _live(P, np.where(isd, out, np.nan))


FUNCS.update({f.__name__: f for f in (holders_rev_growth, holders_share_change)})


# ---------------- 第二十四批（事前登記 2026-12-17，事前登記_第二十四批_協議成交量.md） ----------------
def protocol_volume_growth(P, L_days):
    return _chain_growth(P, L_days, "pv_vol", False)


FUNCS["protocol_volume_growth"] = protocol_volume_growth


# ---------------- 第二十五批（事前登記 2026-12-17，事前登記_第二十五批_借款需求.md） ----------------
def borrow_growth(P, L_days):
    return _chain_growth(P, L_days, "bo_borrowed", True)


def utilization_change(P, L_days):
    isd = ((P.b % 86_400_000) == 16 * 3_600_000)[:, None]
    if "bo_borrowed" not in P.f:
        return np.full(P.f["close"].shape, np.nan)
    with np.errstate(all="ignore"):
        u = np.where(isd & (P.f["bo_tvl"] > 0), P.f["bo_borrowed"] / P.f["bo_tvl"], np.nan)
    d = _df(u)
    return _live(P, np.where(isd, (d - d.shift(L_days * BARS_PER_DAY)).values, np.nan))


FUNCS.update({f.__name__: f for f in (borrow_growth, utilization_change)})


# ---------------- 第二十八批（事前登記 2026-12-17，事前登記_第二十八批_殘差反轉.md） ----------------
def residual_reversal(P, L_days):
    beta = -btc_beta(P, 60)                                   # btc_beta 回傳的是 −beta
    beta = _df(beta).ffill(limit=2).values
    j = P.syms.index("BTCUSDT")
    n = L_days * BARS_PER_DAY
    r = _ret_bars(P, n)
    rb = r[:, j][:, None]
    return _live(P, -(r - beta * rb))


FUNCS["residual_reversal"] = residual_reversal


def liquidity_improvement(P, L_days):
    """近 L 天的 Amihud 非流動性 ÷ 再往前 3L 天的；變得更好交易（比值下降）的做多。"""
    n = L_days * BARS_PER_DAY
    with np.errstate(all="ignore"):
        ill = np.abs(_r1(P)) / P.f["qv"]
    ill = np.where(np.isfinite(ill), ill, np.nan)
    rec = _df(ill).rolling(n, min_periods=n - 1).mean()
    old = _df(ill).shift(n).rolling(3 * n, min_periods=3 * n - 3).mean()
    with np.errstate(all="ignore"):
        out = np.log(rec / old).values
    return _live(P, -out)
FUNCS["liquidity_improvement"] = liquidity_improvement
