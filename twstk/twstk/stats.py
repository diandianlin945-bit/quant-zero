"""Step 2 verdict: compare the rerun with the research line's reference numbers.

The statistics themselves come from the original core.evaluate (via
f1_bridge.evaluate), so nothing here recomputes returns or t-values.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from . import config


def compare_to_reference(res: Dict[str, Dict[str, float]], t_key: str = "t_net") -> Dict[str, object]:
    """Stop rule from the handoff: opposite direction or negative net -> stop.
    'Very different' -> stop too (band chosen conservatively; a person decides)."""
    ref = config.reference()
    issues = []
    for k in ("research", "holdout"):
        net = res[k].get("net_bps", np.nan)
        if net is None or not np.isfinite(net) or net <= 0:
            issues.append(f"{k} 淨利 {net} bps ≤ 0")
    if ref is None:
        issues.append("沒有研究線參考數字（~/twstk/private/reference.json）：只回報，不自動進入第 3 步")
        return {"ok": False, "issues": issues}
    r = res["research"]
    rn, rt = r.get("net_bps", np.nan), r.get(t_key, np.nan)
    if np.isfinite(rn) and abs(rn - ref["research"]["net_bps"]) > 0.35 * ref["research"]["net_bps"]:
        issues.append(f"研究區淨利 {rn:.1f} bps 與參考 {ref['research']['net_bps']:.0f} 差超過 35%")
    if rt is not None and np.isfinite(rt) and rt < 0.5 * ref["research"]["t"]:
        issues.append(f"研究區 t {rt:.2f} 低於參考 {ref['research']['t']} 的一半")
    return {"ok": not issues, "issues": issues}
