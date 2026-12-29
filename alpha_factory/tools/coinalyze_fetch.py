"""Coinalyze 免費 API：每日強制平倉／未平倉量歷史。金鑰由環境的 Network secret 注入（程式只送佔位字串）。
用法：python tools/coinalyze_fetch.py liquidation-history A 輸出資料夾     （A=幣安、6=Bybit、3=OKX）
第 4 個參數（可選）＝symbol 清單 csv；持倉量一律換算美元。
每分鐘 40 次（每個 symbol 算一次）→ 每批 20 個、每批間隔 31 秒；可中斷續跑。"""
import sys, os, json, time, requests
import pandas as pd
ep, ex, out = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
H = {"api_key": "from-network-secret"}; B = "https://api.coinalyze.net/v1"
fm = requests.get(f"{B}/future-markets", headers=H, timeout=60).json()
syms = sorted(x["symbol"] for x in fm if x["exchange"] == ex and x.get("is_perpetual") and x.get("quote_asset") == "USDT")
if len(sys.argv) > 4: syms = sorted(set(syms) & set(pd.read_csv(sys.argv[4]).symbol))     # 可選：只抓清單內的 symbol
USD = {"convert_to_usd": "true"} if ep == "open-interest-history" else {}
meta = {x["symbol"]: x for x in fm}
t1 = int(time.time()); parts = []
for i in range(0, len(syms), 20):
    fn = f"{out}/{ep}_{ex}_{i:05d}.parquet"
    if os.path.exists(fn): continue
    chunk = syms[i:i + 20]
    for k in range(6):
        r = requests.get(f"{B}/{ep}", headers=H, params={"symbols": ",".join(chunk), "interval": "daily", "from": 1546300800, "to": t1, **USD}, timeout=120)
        if r.status_code == 429: time.sleep(float(r.headers.get("Retry-After", 30)) + 1); continue
        if r.ok: break
        print("HTTP", r.status_code, r.text[:200], flush=True); time.sleep(10)
    else: raise SystemExit("failed " + chunk[0])
    rows = [dict(sym=s["symbol"], base=meta[s["symbol"]]["base_asset"], onex=meta[s["symbol"]]["symbol_on_exchange"], **h) for s in r.json() for h in s["history"]]
    pd.DataFrame(rows).to_parquet(fn + ".tmp"); os.replace(fn + ".tmp", fn)
    print(i, len(syms), len(rows), flush=True); time.sleep(31)
print("DONE", flush=True)
