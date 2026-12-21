"""限價單歷史回測 第 2 步：下載幣安 1 分鐘 K 線月檔，只留每天 UTC 00:00～01:00 的 61 根（最低、最高、收盤）。用法：python limit_backtest_1m.py jobs.csv 輸出資料夾"""
import sys, os, io, zipfile, urllib.parse, time, concurrent.futures as cf
import numpy as np, pandas as pd, requests
jobs = pd.read_csv(sys.argv[1]).values.tolist(); OUT = sys.argv[2]
S = requests.Session()
def go(j):
    sym, m = j; out = f"{OUT}/{sym}_{m}.parquet"
    if os.path.exists(out) or os.path.exists(out + ".404"): return "skip"
    q = urllib.parse.quote(sym)
    for k in range(4):
        try:
            r = S.get(f"https://data.binance.vision/data/futures/um/monthly/klines/{q}/1m/{q}-1m-{m}.zip", timeout=120)
            if r.status_code == 404: open(out + ".404", "w").close(); return "404"
            r.raise_for_status(); break
        except Exception as e:
            err = repr(e); time.sleep(3 * 2 ** k)
    else: return "err " + err[:80]
    z = zipfile.ZipFile(io.BytesIO(r.content)); d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[0, 2, 3, 4])
    if not str(d.iloc[0, 0]).isdigit(): d = d.iloc[1:]
    d.columns = ["t", "hi", "lo", "cl"]; d = d.astype(float); d["t"] = d.t.astype("int64"); d["t"] = np.where(d.t > 1e14, d.t // 1000, d.t)
    d = d[(d.t % 86400000) <= 60 * 60000]; d.insert(0, "sym", sym)
    d.to_parquet(out + ".tmp"); os.replace(out + ".tmp", out); return "ok"
st = {}; t = time.time()
with cf.ThreadPoolExecutor(16) as ex:
    for i, r in enumerate(ex.map(go, jobs)):
        k = r.split()[0]; st[k] = st.get(k, 0) + 1
        if k == "err": print(r, flush=True)
        if i % 500 == 0: print(i, len(jobs), st, int(time.time() - t), flush=True)
print("DONE", st, int(time.time() - t), flush=True)
