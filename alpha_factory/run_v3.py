"""方法 v3 主程式。python run_v3.py [ranks|fam|combo]，結果在 output/方法v3/。"""
import json, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from af import precompute
from af.data import DAY_MS, to_ms
from af.library_v3 import *
from af.replay import boot_mean_ci, verdict3
from af.signals import FUNCS
OUT, TMP = ROOT / "output/方法v3", Path("/tmp/v3"); TMP.mkdir(exist_ok=True)
A, Z = to_ms("2023-01-01") // DAY_MS, to_ms("2026-12-01") // DAY_MS
H2 = to_ms("2022-07-01") // DAY_MS
START = to_ms("2021-10-01") // DAY_MS


def ann(x): return float(x.mean() * 365)
def sr(x): return float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else float("nan")
def cut(d, a=A, z=Z): return d[(d.index >= a) & (d.index < z)]
def judge(d):
    x = cut(d); m, ci = boot_mean_ci(x.net, 5000, 20261224); m2, c2 = boot_mean_ci(x.net2, 5000, 20261224)
    eq = x.net.cumsum(); yr = pd.to_datetime(x.index * DAY_MS, unit="ms").year
    return {"年化": m * 365, "區間": [c * 365 for c in ci], "結論": verdict3(m, ci), "夏普": sr(x.net), "波動": float(x.net.std() * 365 ** .5),
            "最大回撤(單利)": float((eq - eq.cummax()).min()), "扣成本前價格": ann(x.gross), "資金費": ann(x.funding), "成本": ann(x.cost),
            "成本加倍": [m2 * 365, [c * 365 for c in c2], verdict3(m2, c2)], "逐年": {str(y): ann(g) for y, g in x.net.groupby(yr)},
            "2022下半年": ann(cut(d, H2, A).net)}


def prep():
    cfg = yaml.safe_load((ROOT / "設定/factory.yaml").read_text())
    P, U, S, _ = precompute.setup(cfg)
    D = attach_old(Daily(P, U, S, cfg["costs"]["fee"]), U)
    D1 = Daily(P, U, S, cfg["costs"]["fee"], delay=1)
    return D, D1


def _fam(k):
    D = _G["D"]; name, fn, Ls = _G["lib"][k]
    raw = [FUNCS[fn](D.P, L) for L in Ls]
    a = np.stack([D.rank(s[D.rows]) for s in raw]); cnt = np.isfinite(a).sum(axis=0)
    with np.errstate(all="ignore"):
        x = np.where(cnt > 0, np.nansum(a, axis=0) / cnt, np.nan)
    has = np.isfinite(x).sum(axis=1)
    s0 = max(int(np.argmax(D.day >= START)), int(np.argmax(has >= 30)))
    W = D.size(x); new = D.simulate(W, start=s0); new.iloc[:s0] = np.nan
    olds = [D.simulate(D.buffered(s), lam=1.0, start=s0) for s in raw]
    old = sum(olds) / len(olds); old.iloc[:s0] = np.nan
    one = olds[Ls.index(3)] if k == "F07" else None
    return k, x.astype("float32"), W.astype("float32"), new, old, one, float(np.median(has[s0:]))


def combine(Ws, om, D):
    """Ws: F×T×C 家族目標；om: T×F 權重 → 相加後總曝險 1。"""
    X = np.einsum("ftc,tf->tc", Ws, om)
    g = np.abs(X).sum(axis=1, keepdims=True)
    return np.where(g > 0, X / np.where(g > 0, g, 1), 0.0)


def ridge(D, xs, h=5):
    """C：每月重估的嶺迴歸。目標＝未來 h 天報酬扣 beta×大盤、除以波動、橫截面去平均、截在 ±3 個標準差。"""
    T, C, F = D.T, D.C, len(xs)
    lr = np.log1p(np.clip(D.ret, -0.95, None)); cs = np.vstack([np.zeros(C), np.cumsum(lr, axis=0)])
    fwd = np.full((T, C), np.nan); fwd[:T - h + 1] = cs[h:] - cs[:-h]
    y = np.where(D.ok, fwd, np.nan); mk = np.nanmean(np.where(D.U, fwd, np.nan), axis=1, keepdims=True)
    y = (y - D.beta * mk) / D.vol; y = y - np.nanmean(y, axis=1, keepdims=True); y = np.clip(y / np.nanstd(y), -3, 3)
    X = np.nan_to_num(np.stack(xs, axis=2)); good = np.isfinite(y) & D.ok
    XX, Xy = np.zeros((T, F, F)), np.zeros((T, F))
    for i in range(T):
        g = good[i]; XX[i] = X[i, g].T @ X[i, g]; Xy[i] = X[i, g].T @ y[i, g]
    i0 = int(np.argmax(D.day >= START)); pred = np.full((T, C), np.nan); coef = {}
    mf = np.where(month_first(D.day))[0]
    for a, i in enumerate(mf):
        e = i - h - 1
        if e - i0 < 180: continue
        G, b = XX[i0:e].sum(axis=0), Xy[i0:e].sum(axis=0)
        w = np.linalg.solve(G + np.eye(F) * np.diag(G).mean(), b); coef[int(D.day[i])] = w
        z = mf[a + 1] if a + 1 < len(mf) else T
        pred[i:z] = X[i:z] @ w
    return np.where(D.ok, pred, np.nan), coef


def pipeline_B(D, xs, starts):
    Ws, net = [], np.full((D.T, len(xs)), np.nan)
    for f, x in enumerate(xs):
        W = D.size(x); W[:starts[f]] = 0; Ws.append(W.astype("float32")); net[starts[f]:, f] = D.simulate(W, start=starts[f]).net.values[starts[f]:]
    om = eb_weights(net, D.day); return combine(np.stack(Ws), om, D), om


def _null(seed):
    D, xs, st = _G["D"], _G["xs"], _G["st"]
    p = np.random.default_rng(seed).permutation(D.C)
    # 同一個對調套用到所有家族：分數改發給另一個幣，再在宇宙內重排
    W, _ = pipeline_B(D, [D.rank(x[:, p]) for x in xs], st); d = cut(D.simulate(W)); return ann(d.gross + d.funding), ann(d.net), sr(d.net)


_G = {}
if __name__ == "__main__":
    t0 = time.time(); step = sys.argv[1]
    if step == "fam":
        _G["D"], D1 = prep(); _G["lib"] = library(); print("載入", time.time() - t0, flush=True)
        with Pool(4) as p: res = p.map(_fam, list(_G["lib"]), chunksize=1)
        pickle.dump((_G["D"], D1, res), open(TMP / "fam.pkl", "wb"), protocol=4)
        t = pd.DataFrame({r[0]: {"名稱": _G["lib"][r[0]][0], "覆蓋": r[6], "新_夏普": sr(cut(r[3]).net), "新_年化": ann(cut(r[3]).net), "新_波動": cut(r[3]).net.std() * 365 ** .5,
             "新_成本": ann(cut(r[3]).cost), "舊_夏普": sr(cut(r[4]).net), "舊_年化": ann(cut(r[4]).net), "舊_波動": cut(r[4]).net.std() * 365 ** .5, "舊_成本": ann(cut(r[4]).cost)} for r in res}).T
        t.to_csv(OUT / "家族_新舊量尺.csv"); print(t.to_string())
        f7 = [r for r in res if r[0] == "F07"][0][5]; print("F07 L3 緩衝帶（對帳應約 +27.7%）", ann(cut(f7).net), sr(cut(f7).net))
        f7.to_csv(OUT / "F07_L3緩衝帶_逐日.csv")
    if step in ("combo", "null"):
        D, D1, res = pickle.load(open(TMP / "fam.pkl", "rb")); names = [r[0] for r in res]; xs = [r[1] for r in res]
        st = [int(np.argmax(np.isfinite(r[3].net.values))) for r in res]
    if step == "null":
        _G.update(D=D, xs=xs, st=st)
        with Pool(4) as p: n = p.map(_null, range(10), chunksize=1)
        n = pd.DataFrame(n, columns=["扣成本前", "淨", "夏普"]); n.to_csv(OUT / "作弊檢查_對調幣.csv", index=False); print(n, n.mean())
    if step == "combo":
        Ws = np.stack([r[2] for r in res]); net = np.stack([r[3].net.values for r in res], axis=1)
        for f, s_ in enumerate(st): Ws[f, :s_] = 0
        sd = np.nanstd(cut(pd.DataFrame(net, index=D.day), START, A), axis=0)
        live = np.isfinite(net)
        omA = live / np.maximum(live.sum(axis=1, keepdims=True), 1)
        omB = eb_weights(net, D.day); pr, coef = ridge(D, xs)
        T_ = {"A等權": combine(Ws, omA, D), "B收縮權重": combine(Ws, omB, D), "C迴歸": D.size(pr)}
        f7 = [r for r in res if r[0] == "F07"][0][5].net
        ev = pd.read_csv("/mnt/project-files/alpha_factory/組合專案用_每日報酬_2022-2026.csv", encoding="utf-8-sig")
        ev.index = pd.to_datetime(ev.date).astype("datetime64[ms]").astype("int64") // DAY_MS
        R, S_ = {}, {}
        for k, W in T_.items():
            d = D.simulate(W); d1 = D1.simulate(W); S_[k] = d.net
            R[k] = judge(d) | {"延後一天年化": ann(cut(d1).net), "與F07相關": float(cut(d).net.corr(cut(f7.to_frame("n")).n)), "與事件相關": float(cut(d).net.corr(ev["開新市場做空"]))}
            print(k, json.dumps(R[k], ensure_ascii=False, default=float), flush=True)
        S_["F07"] = f7; S_["事件"] = ev["開新市場做空"]; S = pd.DataFrame(S_); S.to_csv(OUT / "合成_逐日.csv")
        print(cut(S).corr().round(2))
        w = pd.DataFrame(omB, columns=names, index=pd.to_datetime(D.day * DAY_MS, unit="ms"))
        sdv = np.nanstd(net, axis=0); rk = w * sdv; rk = rk.div(rk.sum(axis=1).replace(0, np.nan), axis=0)
        rk[month_first(D.day)].round(4).to_csv(OUT / "B_每月風險權重.csv"); print(rk["2023":].groupby(rk["2023":].index.year).mean().T.round(3))
        pd.DataFrame(coef, index=names).T.to_csv(OUT / "C_每月係數.csv")
        json.dump(R, open(OUT / "合成結果.json", "w"), ensure_ascii=False, indent=1, default=float)
        # 檢查一：最大 t 值（週區塊、各自置中）
        Y = cut(pd.DataFrame({r[0]: r[4].net for r in res} | {"F07緩衝帶": f7})); wk = (Y.index.values - Y.index.values[0]) // 7
        wks = Y.groupby(wk).sum(min_count=4).iloc[:-1]; t = wks.mean() / (wks.std() / np.sqrt(wks.notna().sum()))
        Zc = (wks - wks.mean()).values; rng = np.random.default_rng(7); mx = []
        for _ in range(5000):
            b = Zc[rng.integers(0, len(Zc), len(Zc))]; mx.append(np.nanmax(np.nanmean(b, 0) / (np.nanstd(b, 0) / np.sqrt(np.isfinite(b).sum(0)))))
        mx = np.array(mx); tt = t.sort_values(ascending=False).head(8)
        print("最大t：", {k: (round(v, 2), round(float((mx >= v).mean()), 3)) for k, v in tt.items()}, "95%線", np.percentile(mx, 95).round(2))
        from scipy.stats import norm
        pw = {s: {f"{y}年": round(float(1 - norm.cdf(1.96 - s * y ** .5)), 3) for y in (.25, .5, 1, 2, 3.92)} for s in (.3, .5, .7, 1, 1.2, 1.5)}
        print(pd.DataFrame(pw).T); json.dump({"最大t": {k: [float(v), float((mx >= v).mean())] for k, v in t.items()}, "鑑別力": pw}, open(OUT / "檢查一.json", "w"), ensure_ascii=False, indent=1)
    print("秒", time.time() - t0)
