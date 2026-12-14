"""每月新考卷（第六批追蹤）：F07 合約主動買賣量差＋緩衝帶（正式追蹤）、合成只價量＋緩衝帶（參考）。
只看 2026-12-01 以後；資料更新方式同 README「每月新考卷」1～4 步。用法：python tools/new_exam_batch6.py
判定（事前登記_第六批_緩衝帶.md）：週區塊重抽 5,000 次三種結論；「通過」才問使用者是否進影子盤（與 v2 同規則）。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from af import precompute, checks
from af.candidates import load_candidates
from af.runner import run_candidate
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
cands, _ = load_candidates(ROOT / "設定" / "families_batch6.yaml")
if (ROOT / "data" / "fees_d1.parquet").exists():          # 第七批 J02 協議收入成長（無法判定，只當參考追蹤；需先用 tools/defillama_fetch.py 更新資料）
    cands += [c for c in load_candidates(ROOT / "設定" / "families_batch7.yaml")[0] if c.family == "J02_fees_growth" and c.n == 10]
if (ROOT / "data" / "large8.parquet").exists():         # 第八批 M01 大單主動買賣差（家族通過；需先用 tools/aggtrades_large.py 補當月逐筆資料）
    cands += [c for c in load_candidates(ROOT / "設定" / "families_batch8.yaml")[0] if c.family == "M01_large_taker" and c.hold == "1d_buf" and c.n == 20]
track = {"M01_large_taker|L3|1d_buf|n20": "正式追蹤（第八批）", "M01_large_taker|L7|1d_buf|n20": "正式追蹤（第八批）",
         "B_F07_taker_imbalance|L3|1d_buf|n20": "正式追蹤", "B_K01|L0|1d_buf|n10": "參考", "B_K01|L0|1d_buf|n20": "參考",
         "J02_fees_growth|L7|3d|n10": "參考", "J02_fees_growth|L14|3d|n10": "參考", "J02_fees_growth|L30|3d|n10": "參考"}
start = to_ms("2026-12-01")
k0 = int(np.searchsorted(P.b, start - 10 * DAY_MS))     # 提前 10 天開跑讓緩衝帶持倉成形，成績只算 12-01 以後
out = {}
for c in [c for c in cands if c.cid in track]:
    d, _ = run_candidate(P, c, U, S, k0, P.T, cfg["simulator"]["candidate_capital"], cfg["costs"]["fee"])
    d = d[d.index >= start // DAY_MS]
    if len(d) < 14:
        out[c.cid] = {"狀態": "資料不足", "天數": len(d)}; continue
    m, ci = boot_mean_ci(d.net, 5000, 20261212)
    out[c.cid] = {"角色": track[c.cid], "天數": len(d), "年化淨報酬": m * 365, "95%區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci),
                  "累積": float((1 + d.net).prod() - 1), "每月": {str(k): float(v) for k, v in d.net.groupby(pd.to_datetime(d.index * DAY_MS, unit="ms").to_period("M")).sum().items()}}
print(json.dumps(out, ensure_ascii=False, indent=1))
