import requests, json, os, sys, datetime as dt, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B="https://data.binance.vision/"
R="/home/user/newdata/raw"
fut=[p.split('/')[-2] for p in json.load(open('/home/user/newdata/data_futures_um_monthly_klines.json'))]
fut=[s for s in fut if s.endswith('USDT')]
spl=set(p.split('/')[-2] for p in json.load(open('/home/user/newdata/data_spot_monthly_klines.json')))
oldspot=set(pd.read_parquet('/home/user/quant-zero/alpha_factory/data/spot_d1.parquet',columns=['sym']).sym.unique())
spot=sorted((oldspot|set(fut))&spl)
months=["2026-09","2026-10","2026-11"]
days=[(dt.date(2026,9,30)+dt.timedelta(d)).isoformat() for d in range(62)]
jobs=[]
for s in fut:
    q=urllib.parse.quote(s)
    for m in months:
        jobs.append(f"data/futures/um/monthly/klines/{q}/1h/{q}-1h-{m}.zip")
        jobs.append(f"data/futures/um/monthly/klines/{q}/1d/{q}-1d-{m}.zip")
        jobs.append(f"data/futures/um/monthly/fundingRate/{q}/{q}-fundingRate-{m}.zip")
    if "metrics" in sys.argv:
        for d in days: jobs.append(f"data/futures/um/daily/metrics/{q}/{q}-metrics-{d}.zip")
for s in spot:
    q=urllib.parse.quote(s)
    for m in months: jobs.append(f"data/spot/monthly/klines/{q}/1d/{q}-1d-{m}.zip")
print(len(fut),len(spot),len(jobs),flush=True)
S=requests.Session(); a=requests.adapters.HTTPAdapter(pool_maxsize=64); S.mount("https://",a)
stat={"ok":0,"404":0,"err":0}
def get(p):
    out=os.path.join(R,urllib.parse.unquote(p))
    if os.path.exists(out) or os.path.exists(out+".404"): return
    os.makedirs(os.path.dirname(out),exist_ok=True)
    for k in range(4):
        try:
            r=S.get(B+p,timeout=60)
            if r.status_code==404: open(out+".404","w").close(); stat["404"]+=1; return
            r.raise_for_status(); open(out+".tmp","wb").write(r.content); os.replace(out+".tmp",out); stat["ok"]+=1; return
        except Exception as e:
            time.sleep(2**k)
    stat["err"]+=1; print("ERR",p,flush=True)
t=time.time()
with ThreadPoolExecutor(48) as ex:
    for i,_ in enumerate(ex.map(get,jobs)):
        if i%5000==0: print(i,stat,int(time.time()-t),flush=True)
print("DONE",stat,int(time.time()-t),flush=True)
