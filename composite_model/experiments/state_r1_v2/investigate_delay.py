"""延遲測試中「一直逆勢」被標記為「延後反而變好」的調查（規格 1.4：需調查）。只用上鎖狀態下的資料（開發期＋驗證期）。"""
from cm.experiment import single_thread
single_thread()
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cm.access import DataAccess
from cm.costs import FEE, SLIP
from cm.experiment import load_config
from cm.scoring import make_periods, sharpe, sharpe_diff
from cm.store import read_clean
from cm.timeutil import HOUR_MS
from experiments.state_r1_v2 import pipeline as PL

HERE = Path(__file__).resolve().parent
cfg = load_config(HERE / "config.yaml")
P = make_periods(cfg["periods"])
acc = DataAccess(cfg["spec_id"], P["test"].start_ms, repairs=False)   # 本輪在地基 v1.0 下定案：不套修補
ctx = PL.Ctx(acc.klines(), acc.funding(), cfg)
m = ctx.P["dev"].mask(ctx.idx) | ctx.P["val"].mask(ctx.idx)
out = {}

# (1) 對時檢查：直接從 K 線原值、用最直白的迴圈重算「一直逆勢」的部位與損益，和正式程式逐筆比對
pack = PL.strat_pack(ctx, 72, 24)
k = ctx.k.set_index("open_time_ms")
rng = np.random.default_rng(7)
ts = rng.choice(ctx.idx[m], 500, replace=False)
bad = 0
for t in ts:
    o = t - 5000 - HOUR_MS                                 # 第 k 根的開盤時間
    sig = np.log(k.loc[o, "close"] / k.loc[o - 24 * HOUR_MS, "close"])       # 只用到第 k 根收盤為止
    pos = -np.sign(sig)
    gross = pos * (k.loc[o + 2 * HOUR_MS, "open"] / k.loc[o + HOUR_MS, "open"] - 1)   # 下一根開盤進、再下一根開盤出
    if abs(pos - pack["pos"]["rev"].loc[t]) > 0 or abs(gross - pack["gross"]["rev"].loc[t]) > 1e-12:
        bad += 1
out["alignment_check"] = {"n": 500, "mismatch": bad}

# (2) 延後 0~3 小時的夏普值（扣成本前 / 後）
rows = {}
for name, h in (("trend", 72), ("rev", 24)):
    rows[name] = {}
    for d in range(4):
        pk = PL.strat_pack(ctx, 72, 24, ctx.F.shift(d))
        rows[name][d] = {"net": sharpe(pk["net"][1][name].values[m]), "gross": sharpe(pk["gross"][name].values[m]),
                         "flips": int((pk["pos"][name].diff().abs().values[m] > 0).sum())}
out["sharpe_by_delay"] = rows

# (3) 差異來自哪裡：原版與延後版的部位只在「訊號剛翻向的那一小時」不同
p0 = pack["pos"]["rev"]
p1 = PL.strat_pack(ctx, 72, 24, ctx.F.shift(1))["pos"]["rev"]
diff_hours = (p0 != p1).values & m
flip_hours = (p0.diff().abs() > 0).values & m
r = ctx.R.values
first_hour = (p0.values * r)[flip_hours]                    # 逆勢打法翻向後第一個小時的損益（扣成本前）
t0 = pack["pos"]["trend"]
tf = (t0.diff().abs() > 0).values & m
first_hour_trend = (t0.values * r)[tf]
out["where_difference_comes_from"] = {
    "hours_positions_differ": int(diff_hours.sum()), "of_which_are_flip_hours": int((diff_hours & flip_hours).sum()),
    "rev_first_hour_after_flip_mean_pct": float(100 * np.nanmean(first_hour)), "rev_n_flips": int(flip_hours.sum()),
    "rev_first_hour_tstat": float(np.nanmean(first_hour) / (np.nanstd(first_hour) / np.sqrt(np.isfinite(first_hour).sum()))),
    "rev_gross_total_pct": float(100 * np.nansum((p0.values * r)[m])),
    "rev_gross_from_first_hours_pct": float(100 * np.nansum(first_hour)),
    "trend_first_hour_after_flip_mean_pct": float(100 * np.nanmean(first_hour_trend)), "trend_n_flips": int(tf.sum()),
    "all_hours_mean_abs_return_pct": float(100 * np.nanmean(np.abs(r[m]))),
}
# (4) 如果是偷看未來，延後應該「變差」而不是變好；順便看訊號延後後、把原本的方向反過來（變成追 24 小時趨勢）的情形
out["logic"] = "偷看未來的特徵延後 1 小時會大幅變差（見地基驗收的假特徵：+59 → −9）。這裡是變好，方向相反。"
(HERE / "output" / "dev" / "延遲測試調查.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
