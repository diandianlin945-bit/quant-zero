# OKX 未平倉量（`okx_open_interest`）

## 這是什麼
第二家交易所 OKX 的 USDT 永續合約未平倉量，用來和幣安的數字**互相對照**。每 1 分鐘一筆。

## 來源
OKX 公開 REST（免帳號）：`GET https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId=BTC-USDT-SWAP`
合約對應：BTCUSDT ↔ `BTC-USDT-SWAP`、ETHUSDT ↔ `ETH-USDT-SWAP`。

## clean 欄位

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | OKX 回應中的資料時間（`ts`） | UTC 毫秒 |
| `available_time_ms` | 我們收到回應的時間 | UTC 毫秒 |
| `symbol` | 對應的幣安合約代號 | BTCUSDT / ETHUSDT |
| `inst_id` / `inst_type` | OKX 的合約代號 / 類型 | — |
| `oi_contracts` | 未平倉量（`oi`） | **張**（BTC-USDT-SWAP 一張 = 0.01 BTC；ETH-USDT-SWAP 一張 = 0.1 ETH） |
| `oi_ccy` | 未平倉量（`oiCcy`） | 幣（BTC / ETH）— **和幣安比較請用這欄** |
| `oi_usd` | 未平倉量（`oiUsd`） | 美元 |

## 可得時間的定義
`available_time_ms` = 我們收到 HTTP 回應的時間。

## 已知問題
- OKX 的 `ts` 是它那邊資料更新的時間，可能比我們查詢的時刻早幾秒。
- 每分鐘取樣一次，不是平均值。
- 「一張合約等於多少幣」是 OKX 的合約規格，若 OKX 更改規格，`oi_contracts` 的意義會變；`oi_ccy` 不受影響。
- 兩家交易所的用戶結構不同，數字本來就不會相等；對照的是變化方向與幅度。
- 尚未用真實資料驗證過欄位。
