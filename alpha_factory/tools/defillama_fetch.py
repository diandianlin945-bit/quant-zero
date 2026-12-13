import json, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
P=json.load(open('protocols.json')); C=json.load(open('chains.json'))
syms=sorted(pd.read_parquet('/home/user/af/alpha_factory/data/h8.parquet',columns=['sym']).sym.unique())
def base(s):
    b=s[:-4]
    for pre in ('1000000','1000'):
        if b.startswith(pre): b=b[len(pre):]
    return b
bm={}
for s in syms:
    if s.endswith('USDT'): bm.setdefault(base(s),[]).append(s)
# 公鏈：同代號多條取 TVL 最大
chain={}
for c in C:
    t=(c.get('tokenSymbol') or '').upper()
    if t in bm and (t not in chain or (c.get('tvl') or 0)>(chain[t][1] or 0)): chain[t]=(c['name'],c.get('tvl') or 0)
prot={}
for p in P:
    t=(p.get('symbol') or '').upper()
    if p.get('category')=='CEX' or t not in bm or t in chain: continue
    prot.setdefault(t,[]).append(p['slug'])
print('chain',len(chain),'prot syms',len(prot),'prot n',sum(map(len,prot.values())),flush=True)
S=requests.Session()
def get(u):
    for k in range(5):
        try:
            r=S.get(u,timeout=60)
            if r.status_code in (400,404): return None
            if r.status_code==429: time.sleep(5*(k+1)); continue
            r.raise_for_status(); return r.json()
        except Exception: time.sleep(2**k)
    print('ERR',u,flush=True); return None
rows_t=[]; rows_f=[]
def do_chain(t):
    j=get(f"https://api.llama.fi/v2/historicalChainTvl/{chain[t][0]}")
    return [(t,int(x['date']),float(x['tvl'])) for x in (j or [])]
def do_prot(slug):
    j=get(f"https://api.llama.fi/protocol/{slug}")
    tv=[(int(x['date']),float(x['totalLiquidityUSD'])) for x in (j or {}).get('tvl',[]) or []]
    f=get(f"https://api.llama.fi/summary/fees/{slug}?dataType=dailyFees")
    fe=[(int(a),float(b)) for a,b in (f or {}).get('totalDataChart',[]) or []]
    return slug,tv,fe
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(do_chain,list(chain)): rows_t+=r
slug2t={s:t for t,ss in prot.items() for s in ss}
with ThreadPoolExecutor(4) as ex:
    for slug,tv,fe in ex.map(do_prot,list(slug2t)):
        t=slug2t[slug]
        rows_t+=[(t,d,v) for d,v in tv]; rows_f+=[(t,d,v) for d,v in fe]
# 公鏈的手續費
def do_chainfee(t):
    f=get(f"https://api.llama.fi/overview/fees/{chain[t][0]}?excludeTotalDataChartBreakdown=true&dataType=dailyFees")
    return [(t,int(a),float(b)) for a,b in (f or {}).get('totalDataChart',[]) or []]
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(do_chainfee,list(chain)): rows_f+=r
def agg(rows,name):
    d=pd.DataFrame(rows,columns=['base','date','v'])
    d['day']=(d.date//86400)
    d=d.groupby(['base','day'],as_index=False).v.sum()   # 同代號多協議相加（同協議同日重複取和前先去重）
    out=[]
    for b,ss in bm.items():
        x=d[d.base==b]
        for s in ss: out.append(x.assign(sym=s))
    o=pd.concat(out)[['sym','day','v']].rename(columns={'v':name}); o['sym']=o.sym.astype('string')
    return o
t=agg(rows_t,'tvl'); f=agg(rows_f,'fees')
t.to_parquet('tvl_d1.parquet'); f.to_parquet('fees_d1.parquet')
print('tvl',t.shape,t.sym.nunique(),'fees',f.shape,f.sym.nunique())
json.dump({'chain':{k:v[0] for k,v in chain.items()},'prot':prot},open('mapping.json','w'),ensure_ascii=False,indent=0)
