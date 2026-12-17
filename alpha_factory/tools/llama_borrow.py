"""第二十五批：DeFiLlama 借貸協議每日借款與鎖倉 → data/borrow_d1.parquet（day, sym, borrowed, tvl）。"""
import re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parent.parent
S = requests.Session()
def get(u):
    for k in range(5):
        try:
            r = S.get(u, timeout=90, headers={"User-Agent": "research-client"})
            if r.status_code in (400, 404, 500, 502):
                return None
            if r.status_code == 429:
                time.sleep(10 * (k + 1)); continue
            r.raise_for_status(); return r.json()
        except Exception:
            time.sleep(2 ** k)
    return None
base = lambda s: re.sub(r"^(1000000|1000)", "", s[:-4])
syms = sorted(pd.read_parquet(ROOT / "data/d1.parquet", columns=["sym"]).sym.unique())
bm = {}
for s in syms:
    if s.endswith("USDT"):
        bm.setdefault(base(s), s)
prots = get("https://api.llama.fi/protocols")
by_id = {str(p.get("id")): p for p in prots}
parents = {}
for p in prots:
    if p.get("parentProtocol"):
        parents[p["slug"]] = p["parentProtocol"]
sym_of = {p["slug"]: (p.get("symbol") or "").upper() for p in prots}
jobs = []
for p in prots:
    if "borrowed" not in (p.get("chainTvls") or {}) and p.get("category") not in ("Lending", "CDP"):
        continue
    t = (p.get("symbol") or "").upper()
    if (not t or t == "-") and p.get("parentProtocol"):
        kids = [q for q in prots if q.get("parentProtocol") == p["parentProtocol"] and (q.get("symbol") or "-") != "-"]
        t = (kids[0]["symbol"].upper() if kids else "")
    if t in bm:
        jobs.append((p["slug"], bm[t]))
print("對到", len(jobs), "個協議、", len({s for _, s in jobs}), "個幣", flush=True)
def one(a):
    slug, sym = a
    j = get(f"https://api.llama.fi/protocol/{slug}") or {}
    b = {int(x["date"]) // 86400: x["totalLiquidityUSD"] for x in (j.get("chainTvls", {}).get("borrowed", {}) or {}).get("tvl", []) or []}
    t = {int(x["date"]) // 86400: x["totalLiquidityUSD"] for x in j.get("tvl", []) or []}
    return sym, pd.DataFrame({"borrowed": pd.Series(b, dtype=float), "tvl": pd.Series(t, dtype=float)})
out = []
with ThreadPoolExecutor(4) as ex:
    for sym, df in ex.map(one, jobs):
        if len(df) and df.borrowed.notna().any():
            out.append(df.rename_axis("day").reset_index().assign(sym=sym))
res = pd.concat(out).groupby(["sym", "day"], as_index=False)[["borrowed", "tvl"]].sum(min_count=1)
res.to_parquet(ROOT / "data/borrow_d1.parquet", index=False)
print("完成", res.shape, res.sym.nunique(), sorted(res.sym.unique()))
