"""獨立覆核（只用開發期資料）：用最笨、最直白的寫法重算一次，確認與正式程式一致。"""
import numpy as np
import pandas as pd

import config as C
from data import load
from features import build_features
from backtest import base_positions, net_pnl, switch_position
from evaluate import forward_targets, ruler_a, sharpe_table, _codes, build_table

d = load(C.DEV_DATA_CUTOFF)
raw, z, sig = build_features(d)
base = base_positions(sig)
net = pd.DataFrame({c: net_pnl(base[c], d) for c in base.columns})
close, fund, vol = d["close"].values, d["fund"].values, d["volume"].values
idx = d.index

# 1) 特徵：隨機抽幾個時刻，用原始定義硬算
rng = np.random.default_rng(1)
for i in rng.integers(6000, len(d) - 30, 5):
    lr = np.diff(np.log(close[: i + 1]))
    ts = lr[-72:].sum() / np.sqrt((lr[-72:] ** 2).sum())
    v24 = np.sqrt((lr[-24:] ** 2).mean())
    vch = v24 / np.sqrt((lr[-720:] ** 2).mean())
    fp = d["fund_print"].values[i - 167: i + 1]
    f7 = np.nanmean(fp)
    vh = vol[i - 23: i + 1].sum() / (vol[i - 719: i + 1].sum() / 30)
    got = raw.iloc[i]
    assert np.allclose([ts, v24, vch, f7, vh], got[C.FEATURES].values, rtol=1e-9), (i, got)
    assert np.sum(~np.isnan(fp)) == 21
    # 分位數：當下值在過去 4320 筆中的排名
    w = raw["vol24"].values[i - 4319: i + 1]
    assert abs((w <= w[-1]).mean() - z["vol24"].iloc[i]) < 1e-3
print("1 特徵定義 OK")

# 2) 損益：追趨勢打法逐小時硬算
i0, i1 = 9000, 12000
p_prev = np.sign(np.log(close[i0 - 1] / close[i0 - 1 - 72]))
for i in range(i0, i1):
    p = np.sign(np.log(close[i] / close[i - 72]))
    pnl = p * (close[i + 1] / close[i] - 1) - p * fund[i + 1] - C.FEE * abs(p - p_prev)
    assert abs(pnl - net["trend"].iloc[i]) < 1e-12
    q = -np.sign(np.log(close[i] / close[i - 24]))
    assert q == base["rev"].iloc[i]
    p_prev = p
print("2 損益與成本 OK；資金費率結算時刻(小時):", sorted(set(idx[fund != 0].hour)))

# 3) 接下來 24 小時的目標
fwd = forward_targets(d, net)
for i in (10000, 20000, 30000):
    assert abs(net["trend"].iloc[i: i + 24].sum() - fwd["trend"].iloc[i]) < 1e-12
    lr = np.diff(np.log(close[i: i + 25]))
    assert abs(np.sqrt((lr ** 2).sum()) - fwd["vol"].iloc[i]) < 1e-12
print("3 後 24 小時目標 OK")

# 4) 區塊抽樣：用迴圈重做，和矩陣版的區間比對
st = pd.read_csv(C.OUT_DIR / "dev" / "states_dev.csv.gz", index_col=0, parse_dates=True)
t0, t1 = pd.Timestamp("2023-07-01"), pd.Timestamp("2024-12-30 23:00")
ra = ruler_a(st["opt1"], fwd, t0, t1)
df = fwd.loc[t0:t1].assign(s=st["opt1"]).dropna()
days = df.index.normalize()
groups = [g for _, g in df.groupby(days)]
r2 = np.random.default_rng(7)
diffs = []
for _ in range(1500):
    pick = r2.integers(0, len(groups), len(groups))
    bs = pd.concat([groups[j] for j in pick])
    diffs.append(bs.loc[bs.s == 3, "trend"].mean() - bs.loc[bs.s == 0, "trend"].mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
p = [x for x in ra["pairs"] if (x["i"], x["j"], x["metric"]) == (0, 3, "trend")][0]
print("4 尺A 區間  矩陣版", np.round(p["ci95"], 5), " 迴圈版", np.round([lo, hi], 5))
assert abs(lo - p["ci95"][0]) < 0.0008 and abs(hi - p["ci95"][1]) < 0.0008

# 5) 夏普值與其抽樣
pt, boot, stats, n, nb = sharpe_table(net[["trend", "bh"]], t0, t1)
x = net.loc[t0:t1, "trend"]
assert abs(pt["trend"] - x.mean() / x.std(ddof=0) * np.sqrt(8760)) < 1e-9
g2 = [g for _, g in net.loc[t0:t1, ["trend", "bh"]].groupby(net.loc[t0:t1].index.normalize())]
dd = []
for _ in range(1500):
    pick = r2.integers(0, len(g2), len(g2))
    bs = pd.concat([g2[j] for j in pick])
    sh = bs.mean() / bs.std(ddof=0) * np.sqrt(8760)
    dd.append(sh["trend"] - sh["bh"])
a = np.percentile(boot["trend"] - boot["bh"], [2.5, 97.5]); b = np.percentile(dd, [2.5, 97.5])
print("5 夏普差區間  矩陣版", np.round(a, 2), " 迴圈版", np.round(b, 2))
assert np.all(np.abs(a - b) < 0.25)

# 6) 切換打法：對照表全選追趨勢時，必須等於一直追趨勢
tab = {str(k): "trend" for k in range(4)}
p = switch_position(st["opt1"], tab, base)
assert (p.loc[st.index] == base["trend"].loc[st.index]).all() and (p.loc[: st.index[0]].iloc[:-1] == 0).all()
print("6 切換打法 OK")
print("全部覆核通過")
