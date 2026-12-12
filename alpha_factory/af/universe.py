"""交易宇宙與滑價分級（規格第三節）。每次選拔（每月 1 日 00:00 UTC）只用當時可得的日 K 線決定：
- 過去 30 天（s 之前的 30 個完整日）日成交額中位數 ≥ 2,000 萬美元，且 30 天都要有資料；
- 上市滿 30 天（第一根日 K 線的日期 ≤ s − 30 天）；
- s 前一天仍有日 K 線（還在交易）。
滑價分級：宇宙內依同一個中位數排名，前 1/3、中 1/3、後 1/3。
這個月的宇宙與滑價等級，用於「收盤時點落在這個月」的每一次決定。"""
import numpy as np

from af.data import DAY_MS, BAR_MS, Panel


def universe_at(P: Panel, s_ms: int, ucfg: dict, tiers):
    day_s = s_ms // DAY_MS
    w = ucfg["median_window_days"]
    m = (P.d1_day >= day_s - w) & (P.d1_day < day_s)
    q = P.d1_qv[m]
    full = np.isfinite(q).sum(axis=0) == w if m.sum() == w else np.zeros(P.C, dtype=bool)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(q), q, np.nan), axis=0) if m.any() else np.full(P.C, np.nan)
    listed = np.isfinite(P.first_day) & (P.first_day <= day_s - ucfg["min_listed_days"])
    last = P.d1_qv[P.d1_day == day_s - 1]
    alive = np.isfinite(last[0]) if len(last) else np.zeros(P.C, dtype=bool)
    inu = full & listed & alive & (med >= ucfg["min_median_daily_quote_volume"])
    slip = np.full(P.C, np.nan)
    idx = np.where(inu)[0]
    if len(idx):
        order = idx[np.argsort(-med[idx], kind="stable")]
        n = len(order)
        for r, j in enumerate(order):
            slip[j] = tiers[0] if r < n / 3 else (tiers[1] if r < 2 * n / 3 else tiers[2])
    return inu, slip, med


def monthly_universe(P: Panel, months: list, ucfg: dict, tiers):
    """回傳 (T, C) 的宇宙與滑價表，依「決定時點（第 k 根收盤）落在哪個月」套用該月月初的結果。"""
    U = np.zeros((P.T, P.C), dtype=bool)
    S = np.full((P.T, P.C), np.nan)
    close_t = P.b + BAR_MS
    info = {}
    for i, s in enumerate(months):
        e = months[i + 1] if i + 1 < len(months) else s + 32 * DAY_MS
        rows = (close_t >= s) & (close_t < e)
        if not rows.any():
            continue
        inu, slip, med = universe_at(P, s, ucfg, tiers)
        U[rows] = inu
        S[rows] = slip
        info[s] = int(inu.sum())
    return U, S, info
