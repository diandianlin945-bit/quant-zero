"""F07 緩衝帶用 2020-03～2021-12 再考（事前登記_F07_2020-2021再考.md）。用原本的逐筆引擎。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af.data import load, month_starts, to_ms, DAY_MS
from af.universe import monthly_universe
from af.candidates import Candidate
from af.runner import run_candidate, score_of
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text())
cfg["data"].update(load_start="2020-01-01", data_end="2023-01-02")
P = load(cfg)
U, S, info = monthly_universe(P, month_starts("2020-02-01", "2023-01-01"), cfg["universe"], cfg["costs"]["slippage_tiers"])
F07 = Candidate("F07", "F07", "", "", "", "1d_buf", "taker_imbalance", 3, 20, "x", "", ())
sc = score_of(P, F07); k0 = int(np.searchsorted(P.b, to_ms("2020-03-01")))
D = {f: run_candidate(P, F07, U, S, k0, P.T, 1e6, cfg["costs"]["fee"], price_field=f, score=sc)[0] for f in ("open", "open1")}
rows = np.where((P.b % DAY_MS) == 16 * 3_600_000)[0]
n = pd.Series({int(P.b[k] // DAY_MS): min(20, int((U[k] & np.isfinite(sc[k])).sum()) // 3) for k in rows})
def j(d, a, z, c="net"):
    x = d[(d.index >= to_ms(a) // DAY_MS) & (d.index < to_ms(z) // DAY_MS)][c]; m, ci = boot_mean_ci(x, 5000, 20261224)
    return {"年化": m * 365, "區間": [q * 365 for q in ci], "結論": verdict3(m, ci), "夏普": float(x.mean() / x.std() * 365 ** .5), "天數": len(x),
            "回撤": float((x.cumsum() - x.cumsum().cummax()).min())}
o = D["open"]; R = {"主考 2020-03～2021-12": j(o, "2020-03-01", "2022-01-01"), "合併 2020-03～2022-12": j(o, "2020-03-01", "2023-01-01"),
     "2022": j(o, "2022-01-01", "2023-01-01"), "2020": j(o, "2020-03-01", "2021-01-01"), "2021": j(o, "2021-01-01", "2022-01-01"),
     "主考成本加倍": j(o, "2020-03-01", "2022-01-01", "net2"), "主考延後1小時": j(D["open1"], "2020-03-01", "2022-01-01")}
x = o[(o.index < to_ms("2022-01-01") // DAY_MS)]; R["主考拆解"] = {c: float(x[c].mean() * 365) for c in ("gross", "funding", "fee", "slip")}
R["每邊檔數_季中位"] = {str(k): float(v) for k, v in n.groupby(pd.to_datetime(n.index * DAY_MS, unit="ms").to_period("Q")).median().items()}
od = ROOT / "output/F07_2020再考"; od.mkdir(exist_ok=True, parents=True); o.to_csv(od / "逐日.csv")
(od / "結果.json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False, indent=0))
