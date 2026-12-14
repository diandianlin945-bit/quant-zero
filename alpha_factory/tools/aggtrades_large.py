# 逐筆大單：下載 aggTrades 月檔 → 每根 8 小時 K 線彙整 → 刪原始檔。一個 (幣, 月) 一個輸出檔，可中斷續跑。
import os, sys, json, time, zipfile, urllib.parse, subprocess
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.csv as pc, requests
BAR = 8 * 3600 * 1000
OUT = "/home/user/agg/parts"; TMP = "/home/user/agg/tmp"
def work(job):
    sym, m = job
    out = f"{OUT}/{sym}_{m}.parquet"
    if os.path.exists(out) or os.path.exists(out + ".404"): return (sym, m, "skip", 0)
    q = urllib.parse.quote(sym)
    url = f"https://data.binance.vision/data/futures/um/monthly/aggTrades/{q}/{q}-aggTrades-{m}.zip"
    fn = f"{TMP}/{sym}_{m}.zip"
    t = time.time()
    for k in range(5):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                if r.status_code == 404:
                    open(out + ".404", "w").close(); return (sym, m, "404", 0)
                r.raise_for_status()
                with open(fn, "wb") as f:
                    for ch in r.iter_content(1 << 22): f.write(ch)
            break
        except Exception as e:
            err = repr(e); time.sleep(3 * 2 ** k)
    else:
        return (sym, m, "err:" + err[:100], 0)
    try:
        z = zipfile.ZipFile(fn); f = z.open(z.namelist()[0])
        hdr = not f.peek(20)[:1].isdigit()
        names = None if hdr else ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
        rd = pc.open_csv(f, read_options=pc.ReadOptions(column_names=names, block_size=1 << 24, use_threads=False),
                         convert_options=pc.ConvertOptions(include_columns=["price", "quantity", "transact_time", "is_buyer_maker"],
                                                           column_types={"is_buyer_maker": "bool", "price": "float64", "quantity": "float64", "transact_time": "int64"}))
        rows = []
        cur_b, cur_x, cur_s = None, [], []
        def flush(bb, xs, ss):
            x = np.concatenate(xs); sl = np.concatenate(ss)
            thr = np.quantile(x, 0.99); L = x >= thr
            rows.append((int(bb), x[L & ~sl].sum(), x[L & sl].sum(), x[~sl].sum(), x[sl].sum(), int(L.sum()), int(len(x))))
        for batch in rd:
            ts = batch.column("transact_time").to_numpy().astype("int64")
            ts = np.where(ts > 10**14, ts // 1000, ts)
            x = batch.column("price").to_numpy() * batch.column("quantity").to_numpy()
            sl = batch.column("is_buyer_maker").to_numpy(zero_copy_only=False).astype(bool)
            bb = (ts // BAR) * BAR
            for u in np.unique(bb):                      # 檔內時間大致遞增；同一根跨批次時累積
                m = bb == u
                if cur_b is not None and u != cur_b:
                    if u < cur_b:                         # 亂序：併回對應的已輸出列不可行 → 視為同一根處理
                        cur_x.append(x[m]); cur_s.append(sl[m]); continue
                    flush(cur_b, cur_x, cur_s); cur_x, cur_s = [], []
                cur_b = u if cur_b is None or u > cur_b else cur_b
                cur_x.append(x[m]); cur_s.append(sl[m])
        if cur_b is not None:
            flush(cur_b, cur_x, cur_s)
        d = pd.DataFrame(rows, columns=["b", "lb", "ls", "ab", "as", "nlarge", "ntr"]); d.insert(0, "sym", sym)
        d.to_parquet(out + ".tmp"); os.replace(out + ".tmp", out)
        return (sym, m, "ok", time.time() - t)
    except Exception as e:
        return (sym, m, "parse:" + repr(e)[:100], 0)
    finally:
        try: os.remove(fn)
        except OSError: pass
if __name__ == "__main__":
    jobs = [tuple(x) for x in json.load(open(sys.argv[1]))]
    jobs.sort(key=lambda x: (x[1], x[0]))
    st = {}; t = time.time()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 6)), maxtasksperchild=20) as p:
        for i, (s, m, r, dt) in enumerate(p.imap_unordered(work, jobs)):
            k = r.split(":")[0]; st[k] = st.get(k, 0) + 1
            if k not in ("ok", "skip", "404"): print("BAD", s, m, r, flush=True)
            if i % 50 == 0: print(i, len(jobs), st, int(time.time() - t), flush=True)
    print("DONE", st, int(time.time() - t), flush=True)
