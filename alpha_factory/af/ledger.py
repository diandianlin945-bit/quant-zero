"""試驗次數帳本（沿用地基 cm/ledger 的規則：每個變體記一筆，同一變體重跑不重複計數）與探索地圖（站 2）。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "composite_model"))
from cm.ledger import Ledger   # noqa: E402

from af.candidates import load_candidates, leaky_candidate, HOLD_DAYS

DATA_AXIS = ["價格", "成交量", "資金費率", "持倉量", "溢價", "主動買賣量", "事件公告", "獨家資料"]
MECH_AXIS = ["反轉", "動能", "持有收益", "擁擠度", "流動性補償", "事件後漂移", "強迫交易的對手盤"]
HOLD_AXIS = list(HOLD_DAYS)


def write_ledger(path, lookbacks):
    cands, fams = load_candidates()
    lg = Ledger(Path(path) / "變體帳本.json")
    for c in cands:
        lg.record(c.cid, "main", f"{c.family_name}｜L={c.L_days}天｜持有{c.hold}｜每邊{c.n}檔")
    lk = leaky_candidate()
    lg.record(lk.cid, "acceptance_only", "驗收第 4 項的偷看未來假候選，不參加重播、不計入變體數")
    cnt = lg.count()
    summary = {
        "家族數": len(fams),
        "變體數": len(cands),
        "回看窗種數": len(lookbacks),
        "回看窗": lookbacks,
        "工廠層級設定組合數（變體 × 回看窗）": len(cands) * len(lookbacks),
        "驗收專用假候選（不計入）": 1,
        "地基帳本計數": cnt,
        "各家族變體數": {f: sum(1 for c in cands if c.family == f) for f in fams},
        "累計（含先前各輪）": {"第一輪 2026-12-12：第一批 12 家族 126 變體 × 3 回看窗": 378,
                              "第二輪 2026-12-12：加入第二批後的整體重播（變體 × 回看窗）": len(cands) * len(lookbacks)
                              if len(fams) > 12 else 0},
        "未測（資料不可得）": ["代幣解鎖：沒有歷史解鎖排程資料，環境連不到外部資料源",
                         "下架公告：沒有公告時間戳；用實際下架日等於偷看未來"],
        "備註": ["散戶多空比不納入（2026-12-11 期末考結案，不得換形式重試）",
                 "家族 7 主動買賣量差：先前單幣檢驗未確認，此處為橫截面新假設"],
    }
    (Path(path) / "試驗次數帳本.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def exploration_map(cands, selections, next_perf, survival):
    """selections：[(月, cid)]；next_perf：{(月, cid): 下月淨報酬}；survival：{cid: [連續存活天數...]}"""
    by = {c.cid: c for c in cands}
    cell = defaultdict(lambda: {"families": set(), "variants": 0, "selected": 0, "next_month": [], "survival_days": []})
    for c in cands:
        x = cell[c.cell]
        x["families"].add(c.family)
        x["variants"] += 1
    for (m, cid) in selections:
        x = cell[by[cid].cell]
        x["selected"] += 1
        if (m, cid) in next_perf:
            x["next_month"].append(next_perf[(m, cid)])
    for cid, ds in survival.items():
        cell[by[cid].cell]["survival_days"] += ds
    rows = []
    for d in DATA_AXIS:
        for m in MECH_AXIS:
            for h in HOLD_AXIS:
                x = cell.get((d, m, h))
                if x is None:
                    rows.append({"資料": d, "機制": m, "持有": h, "家族數": 0, "變體數": 0, "入選次數": 0,
                                 "入選後下月平均淨報酬": None, "平均存活天數": None})
                    continue
                nm = x["next_month"]
                rows.append({"資料": d, "機制": m, "持有": h, "家族數": len(x["families"]), "變體數": x["variants"],
                             "入選次數": x["selected"],
                             "入選後下月平均淨報酬": (sum(nm) / len(nm)) if nm else None,
                             "平均存活天數": (sum(x["survival_days"]) / len(x["survival_days"])) if x["survival_days"] else None})
    return rows
