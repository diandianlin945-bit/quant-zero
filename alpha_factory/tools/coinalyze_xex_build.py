"""把 Coinalyze 三家交易所的 OI／資金費率日資料合成 data/xex_d1.parquet（sym=幣安合約代號, day, oi_a/b/o, fr_a/b/o）。
用法：python tools/coinalyze_xex_build.py /home/user/cz2 /home/user/cz/xsyms.csv"""
import sys, glob
import pandas as pd
src, xs = sys.argv[1], pd.read_csv(sys.argv[2])
m = xs.set_index("symbol"); tag = {"A": "a", "6": "b", "3": "o"}
def rd(ep): return pd.concat([pd.read_parquet(p) for p in glob.glob(f"{src}/{ep}_*.parquet")], ignore_index=True)
oi = rd("open-interest-history"); oi["v"] = oi.c
fr = rd("funding-rate-history"); fr["v"] = fr[["o", "h", "l", "c"]].mean(axis=1)
key = xs[xs.ex == "A"].sort_values("onex").drop_duplicates("nb").set_index("nb").onex      # 幣名 → 幣安代號
out = None
for nm, d in (("oi", oi), ("fr", fr)):
    d = d.assign(ex=d.sym.map(m.ex), nb=d.sym.map(m.nb), day=d.t // 86400)
    if nm == "fr":                                                    # 同所同幣多合約：資金費率取 OI 大的那個，沒有 OI 就取第一個
        big = oi.assign(day=oi.t // 86400).set_index(["sym", "day"]).v
        d = d.join(big.rename("w"), on=["sym", "day"]).sort_values("w", ascending=False)
    else: d = d.sort_values("v", ascending=False)
    d = d.drop_duplicates(["ex", "nb", "day"])
    w = d.pivot(index=["nb", "day"], columns="ex", values="v").rename(columns=lambda e: f"{nm}_{tag[e]}")
    out = w if out is None else out.join(w, how="outer")
out = out.reset_index(); out["sym"] = out.nb.map(key).astype("string"); out = out.dropna(subset=["sym"]).drop(columns="nb")
out.to_parquet("data/xex_d1.parquet"); print(len(out), out.sym.nunique(), out.notna().mean().round(2).to_dict())
