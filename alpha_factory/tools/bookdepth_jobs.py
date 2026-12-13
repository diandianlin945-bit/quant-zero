import sys, json, yaml, numpy as np, pandas as pd
sys.path.insert(0, '.')
from af.precompute import setup
from af.data import month_starts, DAY_MS, BAR_MS
cfg = yaml.safe_load(open('設定/factory.yaml'))
P, U, S, info = setup(cfg)
close_t = P.b + BAR_MS
need = set()
for s in month_starts("2023-01-01", "2026-11-01"):
    k = np.searchsorted(close_t, s)
    syms = [P.syms[j] for j in np.where(U[k])[0]]
    d0 = s // DAY_MS - 8
    e = pd.Timestamp(s, unit='ms') + pd.offsets.MonthBegin(1)
    d1 = int(e.value // 10**6) // DAY_MS
    for sy in syms:
        for d in range(d0, d1):
            need.add((sy, d))
print(len(need), len({x[0] for x in need}))
json.dump(sorted([[a, pd.Timestamp(b*DAY_MS, unit='ms').strftime('%Y-%m-%d')] for a, b in need]), open('/home/user/bd_jobs.json', 'w'))
