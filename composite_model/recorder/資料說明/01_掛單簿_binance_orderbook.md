# 掛單簿（`binance_orderbook`）

## 這是什麼
幣安 USDT 永續合約的掛單簿：買方、賣方各**前 20 檔**的價格與數量。每 10 秒存一張快照。

## 來源
- 幣安合約公開 WebSocket（免帳號）：`wss://fstream.binance.com/public/stream?streams=btcusdt@depth20@500ms/ethusdt@depth20@500ms`
- 交易所每 0.5 秒推送一次完整的前 20 檔；程式隨時保留最新一則，每逢整 10 秒（:00、:10、:20…）把最新一則原樣存下。

## clean 欄位

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 交易所標示的事件時間（原始欄位 `E`） | UTC 毫秒 |
| `available_time_ms` | 我們收到這則訊息的時間 | UTC 毫秒 |
| `snapshot_time_ms` | 這張快照對應的整 10 秒時刻 | UTC 毫秒 |
| `transaction_time_ms` | 交易所撮合引擎時間（`T`） | UTC 毫秒 |
| `symbol` | 合約 | BTCUSDT / ETHUSDT |
| `first_update_id` / `last_update_id` / `prev_last_update_id` | 交易所的更新序號（`U` / `u` / `pu`） | — |
| `best_bid` / `best_ask` | 最佳買價 / 最佳賣價 | USDT |
| `mid` | 中間價 =（最佳買價 + 最佳賣價）÷ 2 | USDT |
| `spread` | 價差 = 最佳賣價 − 最佳買價 | USDT |
| `n_bids` / `n_asks` | 實際檔數（正常為 20） | 檔 |
| `bid_prices` / `bid_qtys` | 買方 20 檔的價格 / 數量，由最佳價往外排 | USDT / 幣（BTC 或 ETH） |
| `ask_prices` / `ask_qtys` | 賣方 20 檔的價格 / 數量，由最佳價往外排 | USDT / 幣 |

## 可得時間的定義
`available_time_ms` = 我們收到該則 WebSocket 訊息的時間。快照內容最多比 `snapshot_time_ms` 早約 0.5 秒（交易所的推送間隔）。

## 已知問題
- **不是每一則都存**：交易所每 0.5 秒推一次，我們只存每 10 秒的那一張（需求如此）。
- 快照時刻手上最新的掛單簿若超過 3 秒舊，該次**不存**（寧缺不捏造），並由斷線／無資料機制記入缺口。
- 只有前 20 檔，看不到更深的掛單。
- 幣安每條連線最長 24 小時，程式會在約 23 小時主動重連，產生一筆約 1 秒的缺口（原因 `planned_reconnect`）。
- 交易所網址在 2026-04 改版過；`/public` 路徑是否正確尚待 VPS 上確認（見 `查證報告.md`）。
- 尚未用真實資料驗證過欄位。
