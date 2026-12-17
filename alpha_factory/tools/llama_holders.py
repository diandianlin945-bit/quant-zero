"""第二十二批：DeFiLlama 協議持有者收入與總手續費（每日）→ data/holders_d1.parquet（day, sym, hrev, fees）。"""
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
plist = get("https://api.llama.fi/overview/fees?excludeTotalDataChart=true&excludeTotalDataChartBreakdown=true&dataType=dailyHoldersRevenue")["protocols"]
pp = get("https://api.llama.fi/config")  # 不一定有；母協議代號改從子協議推
jobs = []
for p in plist:
    slug = p.get("slug") or p.get("module")
    t = sym_of.get(slug, "")
    if (not t or t == "-") and p.get("parentProtocol"):
        kids = [q for q in prots if q.get("parentProtocol") == p["parentProtocol"] and (q.get("symbol") or "-") != "-"]
        t = (kids[0]["symbol"].upper() if kids else "")
    if t in bm:
        jobs.append((slug, bm[t]))
print("對到", len(jobs), "個協議、", len({s for _, s in jobs}), "個幣", flush=True)
def one(a):
    slug, sym = a
    h = get(f"https://api.llama.fi/summary/fees/{slug}?dataType=dailyHoldersRevenue")
    f = get(f"https://api.llama.fi/summary/fees/{slug}?dataType=dailyFees")
    hr = {int(t) // 86400: v for t, v in (h or {}).get("totalDataChart", []) or []}
    fe = {int(t) // 86400: v for t, v in (f or {}).get("totalDataChart", []) or []}
    return sym, pd.DataFrame({"hrev": pd.Series(hr, dtype=float), "fees": pd.Series(fe, dtype=float)})
out = []
with ThreadPoolExecutor(4) as ex:
    for sym, df in ex.map(one, jobs):
        if len(df):
            out.append(df.rename_axis("day").reset_index().assign(sym=sym))
res = pd.concat(out).groupby(["sym", "day"], as_index=False)[["hrev", "fees"]].sum(min_count=1)
res.to_parquet(ROOT / "data/holders_d1.parquet", index=False)
print("完成", res.shape, res.sym.nunique(), sorted(res.sym.unique()))
