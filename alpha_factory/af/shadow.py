"""影子盤模式：資料一根一根進來，每次決定時只拿「到這一根收盤為止」的資料重新計算分數、宇宙、滑價等級，
再交給同一個 Engine 下（假設的）單。回測模式則是先用整段資料一次算好。兩者逐筆成交必須完全相同（驗收第 2 項）。
之後接即時行情時，只要把 feed 換成即時 K 線，這個流程不變。"""
import numpy as np

from af.data import BAR_MS, DAY_MS
from af.candidates import decision_mask, HOLD_DAYS
from af.runner import score_of
from af.sim import Engine
from af.universe import universe_at


def month_start_of(t_ms):
    import pandas as pd
    ts = pd.Timestamp(int(t_ms), unit="ms", tz="UTC")
    return int(pd.Timestamp(year=ts.year, month=ts.month, day=1, tz="UTC").value // 1_000_000)


class ShadowRunner:
    def __init__(self, P_full, cand, cfg, capital):
        self.P = P_full                 # 只用來模擬「即時資料流」：第 k 步只讀第 k 根以前
        self.c = cand
        self.cfg = cfg
        self.eng = Engine(capital, P_full.specs, cfg["costs"]["fee"], P_full.C)
        self.tranches = []
        self.rows = decision_mask(P_full, cand.hold)

    def decide(self, k):
        """第 k 根收盤時（資料只到第 k 根）算出目標權重與滑價等級。"""
        Pt = self.P.truncated(k)
        sc = score_of(Pt, self.c)[k]
        s = month_start_of(Pt.b[k] + BAR_MS)
        inu, slip, _ = universe_at(Pt, s, self.cfg["universe"], self.cfg["costs"]["slippage_tiers"])
        ok = inu & np.isfinite(sc) & np.isfinite(Pt.f["close"][k])
        idx = np.where(ok)[0]
        w = np.zeros(self.P.C)
        ne = min(self.c.n, len(idx) // 3)
        if ne >= 1:
            order = idx[np.argsort(-sc[idx], kind="stable")]
            w[order[:ne]] = 0.5 / ne
            w[order[-ne:]] = -0.5 / ne
        H = HOLD_DAYS[self.c.hold]
        if H and H > 1:
            self.tranches = (self.tranches + [w])[-H:]
            w = np.sum(self.tranches, axis=0) / H
        return w, slip

    def run(self, k0, k1, warm_from=None):
        # 分批持有的家族需要前 H−1 天的批次：從 warm_from 起只算批次、不下單
        if warm_from is not None:
            for k in range(warm_from, k0 - 1):
                if self.rows[k] and HOLD_DAYS[self.c.hold] and HOLD_DAYS[self.c.hold] > 1:
                    self.decide(k)
        slip = None
        for k in range(k0, k1):
            tw = None
            if self.rows[k - 1]:
                tw, slip = self.decide(k - 1)
            elif slip is None:
                s = month_start_of(self.P.b[k - 1] + BAR_MS)
                _, slip, _ = universe_at(self.P.truncated(k - 1), s, self.cfg["universe"], self.cfg["costs"]["slippage_tiers"])
            # 即時資料：這一刻的開盤價與剛結算的資金費率
            self.eng.step(k, self.P.f["open"][k], self.P.f["fund"][k - 1], tw, slip)
        return self.eng
