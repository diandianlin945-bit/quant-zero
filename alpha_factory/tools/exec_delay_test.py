"""延後一小時成交（事前登記_延後一小時成交.md）"""
import sys, json, yaml, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from af import precompute
from af.signals import taker_imbalance
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d"); W = buffered_targets(taker_imbalance(P, 3), U, np.isfinite(P.f["close"]), 20, rows)
res = {}
for tag, a, b in (("練習期", "2023-01-01", "2026-12-01"), ("2022", "2022-01-01", "2023-01-01")):
    k0 = int(np.searchsorted(P.b, to_ms(a))); dd = {}
    for pf in ("open", "open1"):
        eng = run(P, W, k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, price_field=pf, decision_rows=rows)
        d = daily(eng, P, rows); dd[pf] = d[(d.index >= to_ms(a) // DAY_MS) & (d.index < to_ms(b) // DAY_MS)].net
    diff = dd["open1"] - dd["open"]; m, ci = boot_mean_ci(diff, 5000, 20261212)
    res[tag] = {"00:00年化": float(dd["open"].mean() * 365), "01:00年化": float(dd["open1"].mean() * 365), "差": m * 365, "差95%區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci)}
out = ROOT / "output" / "延後一小時成交"; out.mkdir(parents=True, exist_ok=True)
(out / "摘要.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
