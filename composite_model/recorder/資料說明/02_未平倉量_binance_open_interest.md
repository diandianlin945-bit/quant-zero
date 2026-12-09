# 幣安未平倉量（`binance_open_interest`）

## 這是什麼
幣安 USDT 永續合約當下**尚未平倉的合約總量**。每 1 分鐘一筆。

## 來源
幣安合約公開 REST（免帳號）：`GET https://fapi.binance.com/fapi/v1/openInterest?symbol=BTCUSDT`（權重 1）。

## clean 欄位

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 交易所回應中的時間（原始欄位 `time`） | UTC 毫秒 |
| `available_time_ms` | 我們收到回應的時間 | UTC 毫秒 |
| `symbol` | 合約 | BTCUSDT / ETHUSDT |
| `open_interest` | 未平倉量 | 幣（BTCUSDT 為 BTC、ETHUSDT 為 ETH），不是美元 |

## 可得時間的定義
`available_time_ms` = 我們收到 HTTP 回應的時間。

## 已知問題
- 是每分鐘「取樣」一次的當下值，不是每分鐘的平均或收盤值；兩次取樣之間的變化看不到。
- 輪詢對齊每分鐘的 :00 秒，實際收到時間會晚幾十到幾百毫秒。
- 幣安另有歷史端點（`openInterestHist`，5 分鐘粒度、只留 30 天），本程式沒有使用；錄製的價值在於 1 分鐘粒度與精確的收到時間。
- 要換算成美元需自行乘以價格。
- 尚未用真實資料驗證過欄位。
