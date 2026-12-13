"""把公開歷史資料庫下載的 2026-09～11 檔，轉成和舊寬表同格式；舊資料保留到 2026-10-01 之前，之後用新資料。
同時做銜接檢查（2026-09 重疊）。輸出到 /home/user/newdata/panels/。"""
import os, glob, zipfile, io, json, sys
import numpy as np, pandas as pd
# 用法：python archive_merge.py 2026-12   （新資料起點月份；舊資料保留到它之前，前 30 天做銜接檢查）
W=os.environ.get("AF_ARCHIVE_DIR","/home/user/newdata")
R=W+"/raw"; OLD=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data"); OUT=W+"/panels"; os.makedirs(OUT,exist_ok=True)
CUT=int(pd.Timestamp((sys.argv[1] if len(sys.argv)>1 else "2026-10")+"-01",tz="UTC").value//10**6)
H8=8*3600_000; DAY=86400_000
def rd(path, names):
    with zipfile.ZipFile(path) as z:
        b=z.read(z.namelist()[0])
    df=pd.read_csv(io.BytesIO(b),header=None)
    if not str(df.iloc[0,0]).replace('.','').lstrip('-').isdigit():  # 有表頭
        df=df.iloc[1:].reset_index(drop=True)
    df=df.iloc[:,:len(names)]; df.columns=names[:df.shape[1]]
    return df
def ms(x):
    x=pd.to_numeric(x).astype("int64"); return np.where(x>1e14,x//1000,x)
KL=["open_time","open","high","low","close","volume","close_time","quote_volume","count","taker_buy_volume","taker_buy_quote"]
def klines(kind):  # kind: futures 1h / futures 1d / spot 1d
    base={"f1h":"data/futures/um/monthly/klines/*/1h/*.zip","f1d":"data/futures/um/monthly/klines/*/1d/*.zip","s1d":"data/spot/monthly/klines/*/1d/*.zip"}[kind]
    parts=[]
    for f in glob.glob(os.path.join(R,base)):
        d=rd(f,KL); d["sym"]=f.split("/")[-3]; parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    d["open_time"]=ms(d.open_time)
    for c in ["open","high","low","close","quote_volume","taker_buy_quote"]: d[c]=pd.to_numeric(d[c]).astype(float)
    return d.drop_duplicates(["sym","open_time"]).sort_values(["sym","open_time"])
rep={}
def cmp(name, old, new, keys, cols, lo, hi):
    o=old[(old[keys[1]]>=lo)&(old[keys[1]]<hi)]; n=new[(new[keys[1]]>=lo)&(new[keys[1]]<hi)]
    m=o.merge(n,on=keys,suffixes=("_o","_n"))
    r={"old_rows":len(o),"new_rows":len(n),"matched":len(m)}
    for c in cols:
        a,b=m[c+"_o"].astype(float),m[c+"_n"].astype(float)
        rel=(a-b).abs()/np.maximum(a.abs(),1e-12)
        r[c]={"max_rel":float(rel.max()) if len(rel) else None,"n_bad":int((rel>1e-6).sum())}
    rep[name]=r; print(name,json.dumps(r),flush=True)
SEP=CUT-30*DAY
# ---- h8 / op1 / d1
f1h=klines("f1h")
f1h["b"]=(f1h.open_time//H8)*H8
g=f1h.groupby(["sym","b"]).agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),
    qv=("quote_volume","sum"),tbq=("taker_buy_quote","sum"),n=("open","size")).reset_index()
old=pd.read_parquet(f"{OLD}/h8.parquet"); cmp("h8",old,g,["sym","b"],["open","high","low","close","qv","tbq","n"],SEP,CUT)
new=pd.concat([old[old.b<CUT],g[(g.b>=CUT)|~g.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/h8.parquet")
o1=f1h[f1h.open_time%H8==3600_000]; o1=pd.DataFrame({"b":o1.open_time.values-3600_000,"open1":o1.open.values,"sym":o1.sym.values})
old=pd.read_parquet(f"{OLD}/op1.parquet"); cmp("op1",old,o1,["sym","b"],["open1"],SEP,CUT)
new=pd.concat([old[old.b<CUT],o1[(o1.b>=CUT)|~o1.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/op1.parquet")
f1d=klines("f1d")[["open_time","open","high","low","close","quote_volume","taker_buy_quote","sym"]]
old=pd.read_parquet(f"{OLD}/d1.parquet"); cmp("d1",old,f1d,["sym","open_time"],["open","close","quote_volume","taker_buy_quote"],SEP,CUT)
new=pd.concat([old[old.open_time<CUT],f1d[(f1d.open_time>=CUT)|~f1d.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/d1.parquet")
# ---- spot
s1d=klines("s1d")[["open_time","close","sym"]]
old=pd.read_parquet(f"{OLD}/spot_d1.parquet"); cmp("spot_d1",old,s1d,["sym","open_time"],["close"],SEP,CUT)
new=pd.concat([old[old.open_time<CUT],s1d[(s1d.open_time>=CUT)|~s1d.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/spot_d1.parquet")
# ---- funding
parts=[]
for f in glob.glob(os.path.join(R,"data/futures/um/monthly/fundingRate/*/*.zip")):
    d=rd(f,["calc_time","funding_interval_hours","funding_rate"]); d["sym"]=f.split("/")[-2]; parts.append(d)
fu=pd.concat(parts,ignore_index=True); fu["calc_time"]=ms(fu.calc_time); fu["funding_interval_hours"]=pd.to_numeric(fu.funding_interval_hours).astype("int64"); fu["funding_rate"]=pd.to_numeric(fu.funding_rate).astype(float)
fu=fu.drop_duplicates(["sym","calc_time"])
old=pd.read_parquet(f"{OLD}/fund.parquet"); cmp("fund",old,fu,["sym","calc_time"],["funding_rate"],SEP,CUT)
new=pd.concat([old[old.calc_time<CUT],fu[(fu.calc_time>=CUT)|~fu.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/fund.parquet")
# ---- oi (metrics)
parts=[]
for f in glob.glob(os.path.join(R,"data/futures/um/daily/metrics/*/*.zip")):
    try: d=rd(f,["create_time","symbol","sum_open_interest","sum_open_interest_value"])
    except Exception as e: print("bad",f,e); continue
    t=pd.to_datetime(d.create_time,utc=True).values.astype("datetime64[ms]").astype("int64")
    x=pd.DataFrame({"t":t,"oi":pd.to_numeric(d.sum_open_interest_value).astype(float)}); x["b"]=(x.t//H8)*H8
    x=x[x.t-x.b<300_000].sort_values("t").groupby("b").oi.first().reset_index(); x["sym"]=f.split("/")[-2]; parts.append(x)
oi=pd.concat(parts,ignore_index=True).drop_duplicates(["sym","b"])
old=pd.read_parquet(f"{OLD}/oi8.parquet"); cmp("oi8",old,oi,["sym","b"],["oi"],CUT-DAY,CUT)
new=pd.concat([old[old.b<CUT],oi[(oi.b>=CUT)|~oi.sym.isin(old.sym.unique())][old.columns]],ignore_index=True); new["sym"]=new.sym.astype("string"); new.to_parquet(f"{OUT}/oi8.parquet")
json.dump(rep,open(f"{OUT}/銜接檢查.json","w"),ensure_ascii=False,indent=1)
print("MERGE DONE")
