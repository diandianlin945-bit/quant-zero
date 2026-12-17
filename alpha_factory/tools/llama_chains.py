"""第十三批：DeFiLlama 公鏈層級每日資料 → data/chain_d1.parquet（day, sym, stable, dexvol, fees）。對照表見 事前登記_第十三批_公鏈資金流.md。"""
import time, json
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parent.parent
MAP = {"Ethereum": ["ETH"], "Tron": ["TRX"], "BSC": ["BNB"], "Solana": ["SOL"], "Hyperliquid L1": ["HYPE"], "Arbitrum": ["ARB"],
       "Polygon": ["MATIC", "POL"], "Avalanche": ["AVAX"], "XRPL": ["XRP"], "Aptos": ["APT"], "OP Mainnet": ["OP"], "TON": ["TON"],
       "Sui": ["SUI"], "Mantle": ["MNT"], "Stellar": ["XLM"], "Near": ["NEAR"], "Celo": ["CELO"], "Injective": ["INJ"], "Polkadot": ["DOT"],
       "Sonic": ["S"], "Fantom": ["FTM"], "Algorand": ["ALGO"], "Cardano": ["ADA"], "Sei": ["SEI"], "Kaia": ["KAIA", "KLAY"],
       "Cosmos": ["ATOM"], "Starknet": ["STRK"], "zkSync Era": ["ZK"], "Blast": ["BLAST"], "Berachain": ["BERA"], "Kava": ["KAVA"],
       "Hedera": ["HBAR"], "Tezos": ["XTZ"], "EOS": ["EOS"], "Flow": ["FLOW"], "Manta": ["MANTA"], "Metis": ["METIS"], "Moonbeam": ["GLMR"],
       "Harmony": ["ONE"], "Zilliqa": ["ZIL"], "Conflux": ["CFX"], "Neo": ["NEO"], "IOTA": ["IOTA"], "Ronin": ["RON"], "Movement": ["MOVE"],
       "Plasma": ["XPL"], "Linea": ["LINEA"], "Scroll": ["SCR"], "Mode": ["MODE"], "Taiko": ["TAIKO"], "Bitcoin": ["BTC"], "Litecoin": ["LTC"],
       "Doge": ["DOGE"], "Dogecoin": ["DOGE"], "Filecoin": ["FIL"], "Thorchain": ["RUNE"], "Osmosis": ["OSMO"], "Celestia": ["TIA"], "Core": ["CORE"],
       "Astar": ["ASTR"], "Elrond": ["EGLD"], "MultiversX": ["EGLD"], "Ontology": ["ONT"], "Theta": ["THETA"], "Waves": ["WAVES"]}


def get(url):
    for i in range(5):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "research-client"})
            if r.status_code == 200:
                return r.json()
            print("http", r.status_code, url, r.text[:100], flush=True)
            if r.status_code in (400, 404, 500):
                return None
        except Exception as e:
            print("err", e, flush=True)
        time.sleep(5 * (i + 1))
    return None


if __name__ == "__main__":
    parts = {}
    for chain, syms in MAP.items():
        q = requests.utils.quote(chain)
        st = get(f"https://stablecoins.llama.fi/stablecoincharts/{q}")
        dx = get(f"https://api.llama.fi/overview/dexs/{q}?excludeTotalDataChartBreakdown=true")
        fe = get(f"https://api.llama.fi/overview/fees/{q}?excludeTotalDataChartBreakdown=true&dataType=dailyFees")
        cols = {}
        if st:
            cols["stable"] = pd.Series({int(x["date"]) // 86400: (x.get("totalCirculatingUSD") or {}).get("peggedUSD") for x in st})
        if dx and dx.get("totalDataChart"):
            cols["dexvol"] = pd.Series({int(t) // 86400: v for t, v in dx["totalDataChart"]})
        if fe and fe.get("totalDataChart"):
            cols["fees"] = pd.Series({int(t) // 86400: v for t, v in fe["totalDataChart"]})
        if not cols:
            print(chain, "無資料"); continue
        df = pd.DataFrame(cols)
        for s in syms:
            parts.setdefault(s + "USDT", []).append(df)
        print(chain, {k: len(v) for k, v in cols.items()}, flush=True)
        time.sleep(1)
    out = []
    for sym, dfs in parts.items():
        d = dfs[0]
        for x in dfs[1:]:                     # 同一代號多條鏈名（Doge/Dogecoin、Elrond/MultiversX）：取非空的
            d = d.combine_first(x)
        out.append(d.rename_axis("day").reset_index().assign(sym=sym))
    res = pd.concat(out, ignore_index=True)
    for c in ("stable", "dexvol", "fees"):
        if c not in res:
            res[c] = float("nan")
    res.to_parquet(ROOT / "data" / "chain_d1.parquet", index=False)
    print("完成", res.shape, res.sym.nunique())
