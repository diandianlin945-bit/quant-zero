"""每月新考卷（第十一～十九批追蹤）：N02 投機換手、R03 鏈手續費成長（各 4 個登記變體的平均）。只看 2026-12-01 以後。
前置：資料更新同 README「每月新考卷」1～4 步；R03 需先 `python tools/llama_chains.py` 更新 data/chain_d1.parquet；
P01 需先更新 data/supply_d1.parquet（tools/coingecko_supply.py，清單 = 近一年進過宇宙的合約代號 JSON；CoinGecko 免費版約 80 分鐘）。
用法：python tools/new_exam_tracking.py
判定：週區塊重抽 5,000 次三種結論；只記錄。累積 ≥ 3 個月且「通過」才提案進影子盤（使用者 2026-12-17 選 R03 先放新考卷）。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from af import precompute
from af.candidates import load_candidates
from af.runner import run_candidate
from af.data import to_ms, DAY_MS
from af.replay import boot_mean_ci, verdict3
cfg = yaml.safe_load((ROOT / "設定" / "factory.yaml").read_text())
P, U, S, _ = precompute.setup(cfg)
fams = {"N02_churn": "families_batch11.yaml", "R03_chain_fees": "families_batch13.yaml"}
if (ROOT / "data" / "supply_d1.parquet").exists():      # 第十二批 B P01 供給稀釋：需先 python tools/coingecko_supply.py 幣安代號清單.json（約 80 分鐘）
    fams["P01_supply_dilution"] = "families_batch12.yaml"
if (ROOT / "data" / "holders_d1.parquet").exists():      # 第二十二批 T01/T02 持有者收入：需先 python tools/llama_holders.py（約 5 分鐘）
    fams["T01_holders_rev"] = "families_batch22.yaml"; fams["T02_holders_share"] = "families_batch22.yaml"
start = to_ms("2026-12-01"); k0 = int(np.searchsorted(P.b, start - 10 * DAY_MS))
out = {}
for fid, fn in fams.items():
    cs = [c for c in load_candidates(ROOT / "設定" / fn)[0] if c.family == fid]
    nets = []
    for c in cs:
        d, _ = run_candidate(P, c, U, S, k0, P.T, cfg["simulator"]["candidate_capital"], cfg["costs"]["fee"])
        nets.append(d.net[d.index >= start // DAY_MS].rename(c.cid))
    s = pd.concat(nets, axis=1).mean(axis=1)
    if len(s) < 14:
        out[fid] = {"狀態": "資料不足", "天數": len(s)}; continue
    m, ci = boot_mean_ci(s, 5000, 20261212)
    out[fid] = {"天數": len(s), "年化淨報酬": m * 365, "95%區間": [ci[0] * 365, ci[1] * 365], "結論": verdict3(m, ci), "累積": float((1 + s).prod() - 1),
                "每月": {str(k): float(v) for k, v in s.groupby(pd.to_datetime(s.index * DAY_MS, unit="ms").to_period("M")).sum().items()}}
print(json.dumps(out, ensure_ascii=False, indent=1))
