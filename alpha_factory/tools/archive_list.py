import requests, re, sys, json
def ls(prefix):
    out=[]; marker=""
    while True:
        r=requests.get("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",params={"delimiter":"/","prefix":prefix,"marker":marker},timeout=30)
        r.raise_for_status(); t=r.text
        ps=re.findall(r"<Prefix>([^<]+)</Prefix>",t)[1:] if "<CommonPrefixes>" in t else []
        ks=re.findall(r"<Key>([^<]+)</Key>",t)
        out+=ps+ks
        if "<IsTruncated>true</IsTruncated>" not in t: break
        nm=re.findall(r"<NextMarker>([^<]+)</NextMarker>",t)
        marker=nm[0] if nm else (ps+ks)[-1]
    return out
if __name__=="__main__":
    for p in sys.argv[1:]:
        x=ls(p); print(p,len(x)); json.dump(x,open(p.strip('/').replace('/','_')+'.json','w'),ensure_ascii=False)
