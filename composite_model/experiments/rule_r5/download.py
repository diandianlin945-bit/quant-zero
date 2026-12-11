"""第 5 輪補下載：固定名單 10 個幣在 2020-09 ～ 2021-05 的全體帳戶多空比與資金費率（甲段 2021-02 起需要 180 天排名）。
只用 data.binance.vision，逐檔下載。 python -m experiments.rule_r5.download"""
import json

from cm.sources.binance_extra import download
from cm.store import log_event
from experiments.confirm_r4.universe import LIST

if __name__ == "__main__":
    stat = {}
    for s in json.loads(LIST.read_text())["fixed"]:
        for kind, a, b in (("metrics_multi", "2020-09-01", "2021-05-31"), ("funding_multi", "2020-09", "2021-05")):
            for v in download(kind, s, a, b, workers=32, log=False).values():
                stat[f"{kind}:{v}"] = stat.get(f"{kind}:{v}", 0) + 1
        print(s, stat, flush=True)
    log_event("ingest", {"action": "download", "source": "data.binance.vision", "round": "rule_r5", "files": stat})
