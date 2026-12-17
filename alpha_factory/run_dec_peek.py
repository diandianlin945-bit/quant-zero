"""第九批 C 項：12 月 1～16 日新資料先看（只當參考、資金費率當 0、不下結論）。用法：python run_dec_peek.py"""
import sys, json, copy
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute
from af.signals import taker_imbalance
from af.candidates import buffered_targets, decision_mask
from af.sim import run
from af.runner import daily
from af.data import to_ms, DAY_MS
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
cfg = copy.deepcopy(cfg); cfg["data"]["dir"] = "data_dec"; cfg["data"]["data_end"] = "2026-12-17"
P, U, S, _ = precompute.setup(cfg)
rows = decision_mask(P, "1d"); k0 = int(np.searchsorted(P.b, to_ms("2026-10-01")))
out = {}
for L in (3, 7):
    W = buffered_targets(taker_imbalance(P, L), U, np.isfinite(P.f["close"]), 20, rows, width=2.0)
    eng = run(P, W, k0, P.T, 1e6, P.specs, cfg["costs"]["fee"], S, decision_rows=rows)
    d = daily(eng, P, rows)
    for nm, a, b in (("10月", "2026-10-01", "2026-11-01"), ("11月", "2026-11-01", "2026-12-01"), ("12月1-16日", "2026-12-01", "2026-12-17")):
        x = d[(d.index >= to_ms(a) // DAY_MS) & (d.index < to_ms(b) // DAY_MS)]
        out[f"F07 L{L} {nm}"] = dict(累計=float(np.prod(1 + x.net) - 1), 天數=len(x), 扣成本前=float(x.gross.sum()) if "gross" in x else None)
print(json.dumps(out, ensure_ascii=False, indent=1))
Path("output/第九批_穩健度/12月先看.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
