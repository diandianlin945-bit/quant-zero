"""限價單歷史回測 第 3 步：判定（事前登記_限價單歷史回測.md）。用法：python limit_backtest_eval.py /home/user/lim 輸出資料夾"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from af.replay import boot_mean_ci, verdict3
from af.data import to_ms, DAY_MS
src = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
M = pd.concat([pd.read_parquet(p) for p in glob.glob(str(src / "parts" / "*.parquet"))], ignore_index=True)
M["day"] = M.t // DAY_MS; M["mi"] = (M.t % DAY_MS) // 60000
first = M[M.mi < 60].groupby(["sym", "day"]).agg(lo=("lo", "min"), hi=("hi", "max")).reset_index()
c60 = M[M.mi == 59][["sym", "day", "cl"]]          # 第 60 分鐘（00:59 那根）收盤
MK, TK = 0.0002, 0.0005
res = {}
for tag, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
    F = pd.read_parquet(src / f"fills_{tag}.parquet"); D = pd.read_parquet(src / f"daily_{tag}.parquet")
    F["day"] = F.b // DAY_MS
    F = F.merge(first, on=["sym", "day"], how="left").merge(c60, on=["sym", "day"], how="left")
    side = np.sign(F.dq); notional = F.dq.abs() * F.p0
    slip_rate = (F.slip / notional).fillna(0)
    taker = F.fee + F.slip
    have = F.lo.notna() & F.cl.notna() & ~F.forced & np.isfinite(F.p0)
    filled = have & np.where(side > 0, F.lo < F.p0, F.hi > F.p0)
    chase = side * (F.cl / F.p0 - 1)
    lim_cost = np.where(~have, taker, np.where(filled, notional * MK, notional * (chase + TK + slip_rate)))
    F["save"] = taker - lim_cost; F["filled"] = filled; F["have"] = have; F["chase"] = np.where(have & ~filled, chase, np.nan)
    sv = F.groupby("day").save.sum()
    D = D[(D.index >= to_ms(a) // DAY_MS) & (D.index < to_ms(b) // DAY_MS)].copy()
    eq = pd.Series([1e6] * len(D), index=D.index) * (1 + D.net).cumprod().shift(1).fillna(1)
    diff = (sv.reindex(D.index).fillna(0) / eq)
    m, ci = boot_mean_ci(diff, 5000, 20261212)
    m2, ci2 = boot_mean_ci(D.net + diff, 5000, 20261212)
    m0, ci0 = boot_mean_ci(D.net, 5000, 20261212)
    Fp = F[(F.b >= to_ms(a)) & (F.b < to_ms(b))]
    yr = pd.to_datetime(Fp.b, unit="ms").dt.year
    res[tag] = {"資料覆蓋": float(Fp.have.mean()), "1小時成交率": float(Fp.filled[Fp.have].mean()),
                "逐年成交率": {int(k): float(v) for k, v in Fp[Fp.have].groupby(yr[Fp.have]).filled.mean().items()},
                "未成交追價平均bps": float(np.nanmean(Fp.chase) * 1e4),
                "年化省下": m * 365, "省下95%區間": [ci[0] * 365, ci[1] * 365], "判定": verdict3(m, ci),
                "原版年化": m0 * 365, "原版區間": [ci0[0] * 365, ci0[1] * 365],
                "限價版年化": m2 * 365, "限價版區間": [ci2[0] * 365, ci2[1] * 365], "限價版結論": verdict3(m2, ci2)}
(out / "摘要.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
