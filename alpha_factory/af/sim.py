"""模擬器（站 4）：回測、影子盤、（之後的）真錢共用同一套下單邏輯 —— 這個 Engine。

每一步 = 一根 8 小時 K 線的開盤時點 b[k]：
 1. 依開盤價把上一根期間持有的部位結算（價格損益）。
 2. 收付資金費率：結算時點在 (b[k-1], b[k]] 的費率，由上一根期間持有的數量收付（做多且費率為正 = 付錢）。
 3. 已經沒有價格的幣（下架、斷檔）：以最後一個價格強制平倉，照收手續費與滑價。
 4. 若這一步有目標權重：目標數量 = 權重 × 目前淨值 ÷ 開盤價，往零的方向取到合約的數量精度；
    要下的單「數量小於最小數量」或「名目金額小於最低名目金額」→ 視為沒成交（部位不動）。
    例外：把部位整個平掉（目標 0）的單照常成交（幣安的只減倉單不受最低名目金額限制；見實作說明）。
    成交價 = 開盤價 ×（1 ± 滑價），手續費單邊 0.05%。
損益分開記：價格損益、資金費、手續費、滑價 —— 「成本加倍」只要把後兩項乘 2，不必重跑。"""
import numpy as np


class Engine:
    def __init__(self, capital, specs, fee, C):
        self.E = float(capital)
        self.qty = np.zeros(C)
        self.mark = np.full(C, np.nan)
        self.lot = specs["lot"]
        self.min_qty = specs["min_qty"]
        self.min_notional = specs["min_notional"]
        self.fee = fee
        self.fills = []           # (k, 幣序號, 數量變動, 成交價, 手續費, 滑價成本)
        self.rejected = []        # (k, 幣序號, 想下的數量, 名目金額, 原因)
        self.rows = []            # 每步：k, 淨值(步前), 價格損益, 資金費, 手續費, 滑價, 毛曝險, 有成交筆數

    def step(self, k, price, fund_due, target_w=None, slip=None):
        q = self.qty
        held = q != 0
        have = np.isfinite(price)
        e0 = self.E
        # 1. 價格損益
        m = held & have & np.isfinite(self.mark)
        gross = float(np.sum(q[m] * (price[m] - self.mark[m])))
        # 2. 資金費（用開盤價當名目價格）
        fm = held & have & np.isfinite(fund_due)
        fund = -float(np.sum(q[fm] * price[fm] * fund_due[fm]))
        self.mark = np.where(have, price, self.mark)
        self.E += gross + fund
        fee_c = slip_c = 0.0
        nfill = 0
        sl = np.where(np.isfinite(slip), slip, 0.001) if slip is not None else np.full(len(q), 0.001)
        # 3. 沒有價格的持倉：以最後價格強制平倉
        gone = held & ~have
        for j in np.where(gone)[0]:
            px = self.mark[j]
            notional = abs(q[j]) * px
            f, s = notional * self.fee, notional * sl[j]
            self.fills.append((k, int(j), -q[j], px, f, s))
            fee_c += f
            slip_c += s
            q[j] = 0.0
            nfill += 1
        # 4. 調整到目標
        if target_w is not None:
            w = np.where(np.isfinite(target_w) & have, target_w, 0.0)
            with np.errstate(all="ignore"):
                raw = np.where(have, w * self.E / price, 0.0)
            tq = np.trunc(raw / self.lot) * self.lot
            tq = np.where(np.abs(tq) < self.min_qty, 0.0, tq)
            dq = tq - q
            for j in np.where((np.abs(dq) > 1e-12) & have)[0]:
                px = price[j]
                notional = abs(dq[j]) * px
                closing = tq[j] == 0.0
                if not closing and (abs(dq[j]) + 1e-12 < self.min_qty[j] or notional < self.min_notional[j]):
                    self.rejected.append((k, int(j), float(dq[j]), float(notional),
                                          "低於最小數量" if abs(dq[j]) + 1e-12 < self.min_qty[j] else "低於最低名目金額"))
                    continue
                f, s = notional * self.fee, notional * sl[j]
                self.fills.append((k, int(j), float(dq[j]), float(px * (1 + np.sign(dq[j]) * sl[j])), f, s))
                fee_c += f
                slip_c += s
                q[j] = tq[j]
                nfill += 1
        self.E -= fee_c + slip_c
        expo = float(np.nansum(np.abs(q) * np.where(np.isfinite(self.mark), self.mark, 0.0)))
        self.rows.append((k, e0, gross, fund, -fee_c, -slip_c, expo, nfill))
        return self.E


def run(P, targets, k0, k1, capital, specs, fee, slip, price_field="open", decision_rows=None):
    """回測模式：targets[k] 是在第 k 列（第 k 根收盤）決定、於第 k+1 根開盤成交的目標權重；
    decision_rows 是有決定的列（布林）。回傳 Engine。"""
    price = P.f[price_field]
    fund = P.f["fund"]
    eng = Engine(capital, specs, fee, P.C)
    for k in range(k0, k1):
        tw = targets[k - 1] if decision_rows[k - 1] else None
        eng.step(k, price[k], fund[k - 1], tw, slip[k - 1])
    return eng
