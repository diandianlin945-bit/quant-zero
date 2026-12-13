import json, os, io, zipfile, time, requests, pandas as pd, urllib.parse
from concurrent.futures import ThreadPoolExecutor
need = sorted({x[0] for x in json.load(open('/home/user/bd_jobs.json'))})
old = set(pd.read_parquet('/home/user/af/alpha_factory/data/spot_d1.parquet', columns=['sym']).sym.unique())
syms = [s for s in need if s in old]
months = [d.strftime('%Y-%m') for d in pd.date_range('2022-10-01', '2026-11-01', freq='MS')]
S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
def get(a):
    s, m = a; q = urllib.parse.quote(s)
    u = f"https://data.binance.vision/data/spot/monthly/klines/{q}/1d/{q}-1d-{m}.zip"
    for k in range(5):
        try:
            r = S.get(u, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            d = pd.read_csv(z.open(z.namelist()[0]), header=None)
            if not str(d.iloc[0, 0]).isdigit(): d = d.iloc[1:]
            d = d.iloc[:, [0, 4, 7, 10]]; d.columns = ['open_time', 'close', 'quote_volume', 'taker_buy_quote']
            d['sym'] = s; return d
        except Exception as e:
            time.sleep(2 ** k)
    print('ERR', s, m); return None
jobs = [(s, m) for s in syms for m in months]
print(len(syms), len(jobs), flush=True)
with ThreadPoolExecutor(32) as ex: res = [r for r in ex.map(get, jobs) if r is not None]
d = pd.concat(res)
d['open_time'] = pd.to_numeric(d.open_time).astype('int64'); d['open_time'] = d.open_time.where(d.open_time < 1e14, d.open_time // 1000)
d['close'] = d.close.astype(float); d['quote_volume'] = d.quote_volume.astype(float); d['taker_buy_quote'] = d.taker_buy_quote.astype(float)
d.to_parquet('/home/user/spot/spot_qv_d1_v2.parquet'); print(d.shape, d.sym.nunique())
