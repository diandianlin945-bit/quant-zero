"""候選 alpha 的統一格式（規格第四節）與「分數 → 目標權重」。

一個候選 = 家族名稱、地圖格子（資料種類 × 賺錢機制 × 持有時間）、輸入資料、計算式、參數、再平衡頻率、
持有檔數、經濟邏輯一句話。沒有經濟邏輯的候選不得入庫（load_candidates 會直接拒絕）。"""
import itertools
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import yaml

from af.data import DAY_MS, BAR_MS, ROOT

HOLD_DAYS = {"8h": None, "1d": 1, "3d": 3, "7d": 7, "1d_buf": 1}   # 1d_buf：第六批緩衝帶（前 n 買進、掉出前 2n 才賣）
INPUTS = {"short_reversal": ["永續K線"], "momentum": ["永續K線"], "funding_carry": ["資金費率"],
          "oi_surge_flat": ["持倉量", "永續K線"], "volume_shock": ["永續K線（成交額）"], "premium": ["永續K線", "現貨K線"],
          "taker_imbalance": ["永續K線（主動買入額）"], "low_vol": ["永續K線"], "btc_beta": ["永續K線"],
          "near_high": ["永續K線"], "illiquidity": ["永續K線（成交額）"], "session_seasonality": ["永續K線"],
          "leaky_future": ["永續K線（未來）"],
          "listing_age": ["永續日K線（上架日）"], "funding_extreme": ["資金費率"],
          "book_imbalance_1": ["掛單簿深度"], "book_imbalance_5": ["掛單簿深度"],
          "spot_share_change": ["現貨日K線（成交額）", "永續K線（成交額）"],
          "spot_taker_imbalance": ["現貨日K線（主動買入額）"],
          "spot_perp_taker_gap": ["現貨日K線（主動買入額）", "永續K線（主動買入額）"],
          "composite_price": ["8 個價量家族"], "composite_nonprice": ["10 個非價量家族"], "composite_all": ["18 個家族"],
          "tvl_vs_price": ["DeFiLlama 鎖倉量", "永續K線"], "fees_growth": ["DeFiLlama 協議手續費"],
          "large_taker_imbalance": ["逐筆成交（大單）"], "large_minus_all_taker": ["逐筆成交（大單、全部）"],
          "crowded_leverage": ["資金費率", "持倉量"], "churn_ratio": ["永續K線（成交額）", "持倉量"],
          "trade_size_change": ["永續K線（成交額、筆數）"], "max_lottery": ["永續K線"], "skip_momentum": ["永續K線"],
          "basis_change": ["永續K線", "現貨K線"], "return_skew": ["永續K線"],
          "supply_dilution": ["CoinGecko 流通量"], "oi_backed_trend": ["永續K線", "持倉量"],
          "attention_spike": ["永續K線（成交額）"], "funding_vol": ["資金費率"],
          "chain_stable_inflow": ["DeFiLlama 鏈上穩定幣"], "chain_dex_growth": ["DeFiLlama 鏈上 DEX 成交"],
          "chain_fees_growth": ["DeFiLlama 鏈手續費"],
          "asia_volume_share": ["永續K線（分時段成交額）"], "session_taker_gap": ["永續K線（分時段主動買入額）"],
          "asia_return_share": ["永續K線（分時段）"], "asia_return_rev": ["永續K線（分時段）"],
          "oi_to_mcap": ["持倉量", "CoinGecko 流通量"], "perpvol_to_mcap": ["永續K線（成交額）", "CoinGecko 流通量"],
          "holders_rev_growth": ["DeFiLlama 持有者收入"], "holders_share_change": ["DeFiLlama 持有者收入", "DeFiLlama 手續費"],
          "protocol_volume_growth": ["DeFiLlama DEX 成交量"],
          "utilization_change": ["DeFiLlama 借款", "DeFiLlama 鎖倉"], "borrow_growth": ["DeFiLlama 借款"], "residual_reversal": ["永續K線"], "liquidity_improvement": ["永續K線"]}


@dataclass(frozen=True)
class Candidate:
    cid: str
    family: str
    family_name: str
    data: str
    mechanism: str
    hold: str
    fn: str
    L_days: int
    n: int
    logic: str
    direction: str
    inputs: tuple

    @property
    def cell(self):
        return (self.data, self.mechanism, self.hold)

    @property
    def rebalance(self):
        return "每 8 小時" if self.hold == "8h" else "每天 00:00 UTC" + ("" if self.hold == "1d" else f"（分 {HOLD_DAYS[self.hold]} 批）")

    def to_dict(self):
        d = asdict(self)
        d["inputs"] = list(self.inputs)
        d["rebalance"] = self.rebalance
        d["formula"] = f"{self.fn}(L={self.L_days}天) → 橫截面排名，前 {self.n} 檔做多、後 {self.n} 檔做空，多空各半"
        return d


def config_path():
    """工廠設定檔；環境變數 AF_CONFIG 可指定 設定/ 底下的另一個檔（例如新資料驗證的改良版）。"""
    import os
    return ROOT / "設定" / os.environ.get("AF_CONFIG", "factory.yaml")


def factory_cfg():
    return yaml.safe_load(config_path().read_text())


def family_files():
    cfg = factory_cfg()
    return [ROOT / "設定" / x for x in cfg.get("family_files", ["families.yaml"])]


def load_candidates(path=None) -> tuple[list[Candidate], dict]:
    paths = [Path(path)] if path else family_files()
    allf = []
    for pth in paths:
        allf += yaml.safe_load(Path(pth).read_text())["families"]
    flt = factory_cfg().get("candidate_filter") or {}
    out, fams = [], {}
    for f in allf:
        if flt.get("families") and f["id"] not in flt["families"]:
            continue
        if not str(f.get("logic", "")).strip():
            raise ValueError(f"{f['id']} 沒有經濟邏輯，不得入庫")
        fams[f["id"]] = f
        g = f["grid"]
        for L, h, n in itertools.product(g["L_days"], g["hold"], g["n"]):
            if flt.get("holds") and h not in flt["holds"]:
                continue
            cid = f"{f['id']}|L{L}|{h}|n{n}"
            out.append(Candidate(cid, f["id"], f["name"], f["data"], f["mechanism"], h, f["fn"], int(L), int(n),
                                 f["logic"], f["direction"], tuple(INPUTS[f["fn"]])))
    return out, fams


def leaky_candidate() -> Candidate:
    return Candidate("X00_leak|L1|8h|n10", "X00_leak", "偷看未來的假候選（驗收用）", "價格", "反轉", "8h",
                     "leaky_future", 1, 10, "驗收第 4 項專用：故意使用下一根 K 線的報酬，應被三項檢查擋下。",
                     "下一根報酬最高的做多。", ("永續K線（未來）",))


def decision_mask(P, hold):
    if hold == "8h":
        return np.ones(P.T, dtype=bool)
    return (P.b % DAY_MS) == 16 * 3_600_000          # 收盤在 00:00 UTC 的那一根


def raw_targets(score, U, trading, n, rows):
    """每一列決定時：宇宙內、分數有值、當下還在交易的幣排名；前 n 檔各 +0.5/n、後 n 檔各 −0.5/n。
    可用幣太少時 n 縮成「可用幣數 ÷ 3（取整）」。同分依幣序號（穩定排序）。"""
    T, C = score.shape
    W = np.zeros((T, C))
    for k in np.where(rows)[0]:
        ok = U[k] & np.isfinite(score[k]) & trading[k]
        idx = np.where(ok)[0]
        ne = min(n, len(idx) // 3)
        if ne < 1:
            continue
        order = idx[np.argsort(-score[k, idx], kind="stable")]
        W[k, order[:ne]] = 0.5 / ne
        W[k, order[-ne:]] = -0.5 / ne
    return W


def build_targets(P, cand, score, U):
    """回傳 (targets, decision_rows)。3d / 7d：每天的目標 = 最近 H 天各自決定的目標平均（分批持有）。"""
    rows = decision_mask(P, cand.hold)
    cur = np.isfinite(P.f["close"])            # 第 k 根有收盤價（當下還在交易）；不看下一根，避免偷看下架
    if cand.hold == "1d_buf":
        return buffered_targets(score, U, cur, cand.n, rows), rows
    W = raw_targets(score, U, cur, cand.n, rows)
    H = HOLD_DAYS[cand.hold]
    if H and H > 1:
        idx = np.where(rows)[0]
        acc = np.zeros_like(W)
        for i, k in enumerate(idx):
            acc[k] = W[idx[max(0, i - H + 1): i + 1]].sum(axis=0) / H
        W = acc
    return W, rows


def buffered_targets(score, U, trading, n, rows, width=2.0):
    """第六批緩衝帶：多方上一期持有、這一期排名仍在前 2n 的續抱，空位由排名最前、尚未持有的補滿 n 檔；空方對稱。
    不在宇宙／沒分數／停止交易的幣出場。可用幣太少時 n 照 raw_targets 縮成「可用幣數 ÷ 3」。"""
    T, C = score.shape
    W = np.zeros((T, C))
    longs, shorts = set(), set()
    for k in np.where(rows)[0]:
        ok = U[k] & np.isfinite(score[k]) & trading[k]
        idx = np.where(ok)[0]
        ne = min(n, len(idx) // 3)
        if ne < 1:
            longs, shorts = set(), set()
            continue
        order = idx[np.argsort(-score[k, idx], kind="stable")]
        kk = int(round(width * ne))
        top2, bot2 = set(order[:kk].tolist()), set(order[-kk:].tolist())
        newL = [j for j in order if j in longs and j in top2][:ne]
        for j in order:
            if len(newL) >= ne:
                break
            if j not in newL:
                newL.append(j)
        rev = order[::-1]
        newS = [j for j in rev if j in shorts and j in bot2 and j not in newL][:ne]
        for j in rev:
            if len(newS) >= ne:
                break
            if j not in newS and j not in newL:
                newS.append(j)
        longs, shorts = set(newL), set(newS)
        W[k, newL] = 0.5 / ne
        W[k, newS] = -0.5 / ne
    return W
