# 下載 bookDepth 日檔並當場彙整成每根 8 小時 K 線的掛單失衡平均；原始檔不落地。
import io, json, os, sys, time, zipfile, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np, pandas as pd, requests
B = "https://data.binance.vision/data/futures/um/daily/bookDepth/"
OUT = "/home/user/bd/parts"
BAR = 8 * 3600 * 1000
_S = None
def sess():
    global _S
    if _S is None:
        _S = requests.Session(); _S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
    return _S
def one(job):
    sym, day = job
    q = urllib.parse.quote(sym)
    url = f"{B}{q}/{q}-bookDepth-{day}.zip"
    for k in range(5):
        try:
            r = sess().get(url, timeout=60)
            if r.status_code == 404:
                return ("404", sym, day, None)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            df = pd.read_csv(z.open(z.namelist()[0]))
            break
        except Exception as e:
            err = repr(e); time.sleep(2 ** k)
    else:
        return ("err", sym, day, err)
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ms").astype("int64")
    df = df.assign(ts=ts.values)
    w = df.pivot_table(index="ts", columns="percentage", values="notional", aggfunc="last")
    res = {}
    for p in (1, 5):
        if p in w.columns and -p in w.columns:
            bid, ask = w[-p], w[p]
            res[p] = (bid - ask) / (bid + ask)
    if not res:
        return ("nocol", sym, day, list(map(str, w.columns)))
    o = pd.DataFrame(res)
    o["b"] = (o.index.values // BAR) * BAR
    g = o.groupby("b")
    a = g.mean(); a.columns = [f"imb{c}" for c in a.columns]
    a["nsnap"] = g.size()
    a = a.reset_index(); a.insert(0, "sym", sym)
    return ("ok", sym, day, a)
def chunk(args):
    i, jobs = args
    fn = f"{OUT}/part_{i:05d}.parquet"
    if os.path.exists(fn):
        return i, {}
    st = {}; rows = []; bad = []
    with ThreadPoolExecutor(12) as ex:
        for s, sym, day, a in ex.map(one, jobs):
            st[s] = st.get(s, 0) + 1
            if s == "ok": rows.append(a)
            else: bad.append([s, sym, day, str(a)[:200]])
    df = pd.concat(rows) if rows else pd.DataFrame()
    df.to_parquet(fn + ".tmp"); os.replace(fn + ".tmp", fn)
    json.dump(bad, open(f"{OUT}/bad_{i:05d}.json", "w"))
    return i, st
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [tuple(x) for x in json.load(open(sys.argv[1]))]
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else len(jobs)
    jobs = jobs[:lim]
    CH = 500
    chunks = [(i, jobs[i * CH:(i + 1) * CH]) for i in range((len(jobs) + CH - 1) // CH)]
    t = time.time(); tot = {}
    with Pool(int(os.environ.get("NP", 4))) as pool:
        for i, st in pool.imap_unordered(chunk, chunks):
            for k, v in st.items(): tot[k] = tot.get(k, 0) + v
            print(i, tot, int(time.time() - t), flush=True)
    print("DONE", tot, int(time.time() - t), flush=True)
