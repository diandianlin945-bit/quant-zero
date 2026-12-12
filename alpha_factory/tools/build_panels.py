"""在使用者電腦上把 screen500_v1 / census_v1 的逐幣檔壓成幾個寬表，給 alpha 工廠用。
只讀來源，輸出寫到 alpha_factory/_transfer/。不讀多空比欄位（規格第二節不納入）。"""
import os, sys, glob, time, pathlib
import numpy as np, pandas as pd
H = pathlib.Path.home()/"mnt/01_量化交易"
S5 = H/"labs/screen500_v1/data"; SPOT = H/"labs/census_v1/data/spot"
OUT = H/"alpha_factory/_transfer"; OUT.mkdir(parents=True, exist_ok=True)
which = sys.argv[1:] or ["d1","h8","fund","spot","oi"]
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
def sym(p): return os.path.basename(p)[:-8]
if "d1" in which:
    fs=sorted(glob.glob(str(S5/"klines_1d/*.parquet"))); parts=[]
    for f in fs:
        d=pd.read_parquet(f,columns=["open_time","open","high","low","close","quote_volume","taker_buy_quote"]); d["sym"]=sym(f); parts.append(d)
    pd.concat(parts).to_parquet(OUT/"d1.parquet"); log("d1",len(fs))
if "fund" in which:
    fs=sorted(glob.glob(str(S5/"funding/*.parquet"))); parts=[]
    for f in fs:
        d=pd.read_parquet(f); d["sym"]=sym(f); parts.append(d)
    pd.concat(parts).to_parquet(OUT/"fund.parquet"); log("fund",len(fs))
if "spot" in which:
    fs=sorted(glob.glob(str(SPOT/"*.parquet"))); parts=[]
    for f in fs:
        d=pd.read_parquet(f); d["sym"]=sym(f); parts.append(d)
    pd.concat(parts).to_parquet(OUT/"spot_d1.parquet"); log("spot",len(fs), list(parts[0].columns))
if "h8" in which:
    fs=sorted(glob.glob(str(S5/"klines_1h/*.parquet"))); parts=[]
    for i,f in enumerate(fs):
        d=pd.read_parquet(f,columns=["open_time","open","high","low","close","quote_volume","taker_buy_quote"])
        d["b"]=(d.open_time//(8*3600_000))*(8*3600_000)
        g=d.groupby("b").agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),
            qv=("quote_volume","sum"),tbq=("taker_buy_quote","sum"),n=("open","size"))
        g["sym"]=sym(f); parts.append(g.reset_index().astype({"open":"float64"}))
        if i%100==0: log("h8",i)
    pd.concat(parts).to_parquet(OUT/"h8.parquet"); log("h8 done",len(fs))
if "oi" in which:
    fs=sorted(glob.glob(str(S5/"metrics/*.parquet"))); parts=[]
    for i,f in enumerate(fs):
        d=pd.read_parquet(f,columns=["create_time","sum_open_interest_value"])
        t=pd.to_datetime(d.create_time,utc=True).values.astype("datetime64[ms]").astype("int64")
        d=pd.DataFrame({"t":np.asarray(t,dtype="int64"),"oi":d.sum_open_interest_value.values})
        # 8 小時邊界上的快照：取 [邊界, 邊界+5分) 內的第一筆 —— 持倉量是時點量，屬於邊界那一刻
        d["b"]=(d.t//(8*3600_000))*(8*3600_000)
        g=d[d.t-d.b<300_000].groupby("b").oi.first().reset_index(); g["sym"]=sym(f); parts.append(g)
        if i%100==0: log("oi",i)
    pd.concat(parts).to_parquet(OUT/"oi8.parquet"); log("oi done",len(fs))
log("ALL DONE", which)
if "op1" in which:   # 延遲測試用：每根 8 小時 K 線開盤後 1 小時的開盤價
    fs=sorted(glob.glob(str(S5/"klines_1h/*.parquet"))); parts=[]
    for f in fs:
        d=pd.read_parquet(f,columns=["open_time","open"])
        d=d[d.open_time%(8*3600_000)==3600_000]
        parts.append(pd.DataFrame({"b":d.open_time.values-3600_000,"open1":d.open.values,"sym":sym(f)}))
    pd.concat(parts).to_parquet(OUT/"op1.parquet"); log("op1 done",len(fs))
