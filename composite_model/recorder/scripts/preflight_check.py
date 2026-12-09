#!/usr/bin/env python3
"""上線前連線預檢：在 VPS 上逐一測試每個資料來源連不連得到，並檢查主機環境。

  python scripts/preflight_check.py --config /etc/composite-recorder/config.yaml

只做「讀取一次」的公開請求，不寫任何資料、不需要任何金鑰。
每個來源會顯示：正常 / 被地區限制 / 被網站防火牆擋 / 連不到。
"""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import aiohttp  # noqa: E402

from qz_recorder.config import Config  # noqa: E402


def classify(status: int, headers: dict) -> str:
    if status == 200:
        return "正常"
    if status == 451:
        return "被地區限制（HTTP 451：這台 VPS 所在的國家/機房被此交易所封鎖）"
    if status in (202, 403) or "x-amzn-waf-action" in headers:
        return f"被網站防火牆擋下（HTTP {status}）"
    if status in (418, 429):
        return f"被限流（HTTP {status}）"
    return f"異常（HTTP {status}）"


async def http_probe(session, name, method, url, check, **kw):
    try:
        async with session.request(method, url, timeout=aiohttp.ClientTimeout(total=15), **kw) as r:
            body = await r.text()
            headers = {k.lower(): v for k, v in r.headers.items()}
            verdict = classify(r.status, headers)
            if r.status == 200:
                try:
                    if not check(json.loads(body)):
                        verdict = "回應格式與官方文件不符（請回報）"
                except ValueError:
                    verdict = "回應不是 JSON（請回報）"
            return name, verdict, body[:100].replace("\n", " ")
    except asyncio.TimeoutError:
        return name, "連不到（逾時）", ""
    except aiohttp.ClientError as e:
        return name, f"連不到（{type(e).__name__}）", str(e)[:100]


async def ws_probe(session, name, url, wait_s, need_message):
    try:
        async with session.ws_connect(url, timeout=aiohttp.ClientWSTimeout(ws_close=3), heartbeat=10) as ws:
            try:
                msg = await ws.receive(timeout=wait_s)
            except asyncio.TimeoutError:
                if need_message:
                    return name, f"連得上但 {wait_s} 秒內沒有任何資料（網址可能已停用，請回報）", ""
                return name, "正常（已連上；強平事件不一定隨時有，沒收到資料是正常的）", ""
            if msg.type == aiohttp.WSMsgType.TEXT:
                return name, "正常", msg.data[:100]
            return name, f"異常（收到 {msg.type.name}）", ""
    except aiohttp.WSServerHandshakeError as e:
        return name, classify(e.status, {}), ""
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
        return name, f"連不到（{type(e).__name__}）", str(e)[:100]


async def probes(config: Config):
    c = config.collector
    sym = config.symbols[0]
    out = []
    async with aiohttp.ClientSession(trust_env=True, headers={"User-Agent": "composite-recorder-preflight"}) as s:
        b = c("binance_open_interest")["rest_base"].rstrip("/")
        t0 = time.time()
        out.append(await http_probe(s, "幣安 未平倉量 REST", "GET", f"{b}/fapi/v1/openInterest",
                                    lambda d: "openInterest" in d, params={"symbol": sym}))
        for label, path in (("大戶帳戶多空比", "topLongShortAccountRatio"), ("大戶持倉多空比", "topLongShortPositionRatio"),
                            ("全體多空比", "globalLongShortAccountRatio")):
            out.append(await http_probe(s, f"幣安 {label} REST", "GET", f"{b}/futures/data/{path}",
                                        lambda d: isinstance(d, list) and "longShortRatio" in d[0],
                                        params={"symbol": sym, "period": "5m", "limit": "1"}))
        ob, lq = c("binance_orderbook"), c("binance_liquidations")
        out.append(await ws_probe(s, "幣安 掛單簿 WebSocket",
                                  f"{ob['ws_base'].rstrip('/')}/stream?streams={sym.lower()}{ob['stream_suffix']}", 10, True))
        out.append(await ws_probe(s, "幣安 強平 WebSocket",
                                  f"{lq['ws_base'].rstrip('/')}/stream?streams={sym.lower()}{lq['stream_suffix']}", 5, False))
        o = c("okx_open_interest")
        out.append(await http_probe(s, "OKX 未平倉量 REST", "GET", f"{o['rest_base'].rstrip('/')}/api/v5/public/open-interest",
                                    lambda d: d.get("code") == "0" and d["data"],
                                    params={"instType": "SWAP", "instId": o["inst_ids"][sym]}))
        oa = c("okx_announcements")
        out.append(await http_probe(s, "OKX 公告 API", "GET", f"{oa['rest_base'].rstrip('/')}/api/v5/support/announcements",
                                    lambda d: d.get("code") == "0" and "details" in d["data"][0], params={"page": "1"}))
        ba = c("binance_announcements")
        out.append(await http_probe(s, "幣安 公告（非官方網頁端點）", "GET", f"{ba['rest_base'].rstrip('/')}{ba['list_path']}",
                                    lambda d: "catalogs" in d["data"], params=ba["list_params"]))
        dl = c("defillama_stablecoins")
        out.append(await http_probe(s, "DefiLlama 穩定幣", "GET", f"{dl['rest_base'].rstrip('/')}/stablecoins",
                                    lambda d: bool(d["peggedAssets"]), params={"includePrices": "true"}))
        hl = c("hyperliquid_overview")
        out.append(await http_probe(s, "Hyperliquid 市場概況", "POST", f"{hl['rest_base'].rstrip('/')}/info",
                                    lambda d: "universe" in d[0], json={"type": "metaAndAssetCtxs"}))
        # clock: compare with Binance server time
        clock = "無法比對（幣安連不到）"
        try:
            async with s.get(f"{b}/fapi/v1/time", timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status == 200:
                    server = (await r.json())["serverTime"]
                    diff = time.time() * 1000 - server
                    clock = f"本機時鐘與幣安相差約 {diff:+.0f} 毫秒" + ("（正常）" if abs(diff) < 1000 else "（偏差過大，請開啟 NTP 校時）")
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError):
            pass
        _ = t0
    return out, clock


def host_checks(config: Config) -> list[tuple[str, str]]:
    rows = [("Python 版本", f"{sys.version.split()[0]}" + ("（可）" if sys.version_info >= (3, 10) else "（需 3.10 以上）"))]
    target = config.data_dir if config.data_dir.exists() else config.data_dir.parent
    try:
        du = shutil.disk_usage(str(target if target.exists() else "/"))
        rows.append(("磁碟（資料夾所在）", f"共 {du.total / 1e9:.1f} GB，剩 {du.free / 1e9:.1f} GB，已用 {100 * du.used / du.total:.0f}%"))
    except OSError as e:
        rows.append(("磁碟", f"無法讀取：{e}"))
    try:
        mem = {ln.split(":")[0]: int(ln.split()[1]) for ln in open("/proc/meminfo") if ":" in ln}
        rows.append(("記憶體", f"共 {mem['MemTotal'] / 1e6:.2f} GB，可用 {mem.get('MemAvailable', 0) / 1e6:.2f} GB"))
    except (OSError, ValueError, KeyError):
        pass
    rows.append(("CPU 核心數", str(os.cpu_count())))
    ctrl = Path("/sys/fs/cgroup/cgroup.controllers")
    if ctrl.exists():
        have = ctrl.read_text().split()
        rows.append(("資源上限功能 (cgroup v2)", "可用" if {"memory", "cpu"} <= set(have)
                     else f"部分不可用（目前只有：{' '.join(have)}）→ MemoryMax/CPUQuota 可能無效，請回報"))
    else:
        rows.append(("資源上限功能 (cgroup v2)", "找不到 cgroup v2 → MemoryMax/CPUQuota 可能無效，請回報"))
    try:
        ntp = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        rows.append(("系統自動校時 (NTP)", "已同步" if ntp == "yes" else f"未同步（{ntp or '未知'}）→ 請開啟，否則時間戳不可信"))
    except (OSError, subprocess.SubprocessError):
        rows.append(("系統自動校時 (NTP)", "無法判斷（沒有 timedatectl）"))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", default=None)
    ap.add_argument("--skip-host", action="store_true")
    a = ap.parse_args()
    config = Config.load(a.config)
    results, clock = asyncio.run(probes(config))
    print("== 資料來源連線 ==")
    bad = 0
    for name, verdict, sample in results:
        ok = verdict.startswith("正常")
        bad += not ok
        print(f"[{'OK' if ok else '!!'}] {name}：{verdict}")
    print(f"\n時鐘：{clock}")
    if not a.skip_host:
        print("\n== 主機環境 ==")
        for k, v in host_checks(config):
            print(f"{k}：{v}")
    print("\n結論：" + ("全部來源都連得到，可以啟動。" if bad == 0 else
                        f"有 {bad} 個來源有問題。請把以上輸出整段交給工程師；在問題解決前，其他正常的來源仍可先開始錄。"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
