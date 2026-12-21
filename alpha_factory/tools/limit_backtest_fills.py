"""限價單歷史回測 第 1 步：重跑 F07 L3 n20 緩衝帶，存每筆成交與每日結果（事前登記_限價單歷史回測.md）。"""
import sys, yaml, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from af import precompute
from af.signals import taker_imbalance
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d")
W = buffered_targets(taker_imbalance(P, 3), U, np.isfinite(P.f["close"]), 20, rows)
for tag, start in (("練習期", "2023-01-01"), ("2022", "2022-01-01")):
    k0 = int(np.searchsorted(P.b, to_ms(start)))
    eng = run(P, W, k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
    F = pd.DataFrame(eng.fills, columns=["k", "j", "dq", "px", "fee", "slip"])
    F["b"] = P.b[F.k.values]; F["sym"] = [P.syms[j] for j in F.j]; F["p0"] = P.f["open"][F.k.values, F.j.values]
    F["forced"] = ~np.isfinite(F.p0) | (F.b % 86400000 != 0)
    F.to_parquet(out / f"fills_{tag}.parquet")
    daily(eng, P, rows).to_parquet(out / f"daily_{tag}.parquet")
    print(tag, len(F), F.b.min(), F.b.max())
