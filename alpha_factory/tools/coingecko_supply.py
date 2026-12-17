"""第十二批：CoinGecko 免費 API 抓流通量（市值 ÷ 價格），365 天日資料 → data/supply_d1.parquet（day, sym, supply）。
用法：python tools/coingecko_supply.py 幣安代號清單.json"""
import json, re, sys, time
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parent.parent
B = "https://api.coingecko.com/api/v3"
H = {"User-Agent": "research-client"}


def get(url, params=None):
    for i in range(8):
        r = requests.get(url, params=params, headers=H, timeout=30)
        if r.status_code == 200:
            return r.json()
        print("http", r.status_code, r.text[:120], flush=True)
        time.sleep(30 * (i + 1) if r.status_code == 429 else 10)
    return None


def base(sym):
    s = sym[:-4] if sym.endswith("USDT") else sym
    return re.sub(r"^(1000000|1000|1M)", "", s).lower()


if __name__ == "__main__":
    syms = json.load(open(sys.argv[1]))
    mk = []
    for page in range(1, 5):
        mk += get(f"{B}/coins/markets", {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": page}) or []
        time.sleep(4)
    best = {}
    for c in mk:
        s = c["symbol"].lower()
        if s not in best or (c.get("market_cap") or 0) > (best[s].get("market_cap") or 0):
            best[s] = c
    rows, miss = [], []
    for sym in syms:
        c = best.get(base(sym))
        if not c:
            miss.append(sym); continue
        js = get(f"{B}/coins/{c['id']}/market_chart", {"vs_currency": "usd", "days": 365, "interval": "daily"})
        time.sleep(4)
        if not js:
            miss.append(sym); continue
        p = pd.DataFrame(js["prices"], columns=["t", "p"]).set_index("t")
        m = pd.DataFrame(js["market_caps"], columns=["t", "m"]).set_index("t")
        x = p.join(m, how="inner")
        x = x[(x.p > 0) & (x.m > 0)]
        x = x[x.index % 86_400_000 == 0]                       # 只留整點日資料（最後一筆是即時值）
        for t, r in x.iterrows():
            rows.append((int(t // 86_400_000), sym, c["id"], r.m / r.p))
        print(sym, c["id"], len(x), flush=True)
    df = pd.DataFrame(rows, columns=["day", "sym", "cg_id", "supply"])
    df.to_parquet(ROOT / "data" / "supply_d1.parquet", index=False)
    (ROOT / "data" / "supply_對照.json").write_text(json.dumps({"對不到": miss, "筆數": len(df)}, ensure_ascii=False, indent=1))
    print("完成", len(df), "對不到", len(miss))
