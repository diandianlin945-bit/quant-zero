# 強平／爆倉單（`binance_liquidations`）

## 這是什麼
幣安 USDT 永續合約上被**強制平倉**的委託：每一筆的方向、價格、數量。即時錄。

## 來源
幣安合約公開 WebSocket（免帳號）：`wss://fstream.binance.com/market/stream?streams=btcusdt@forceOrder/ethusdt@forceOrder`

## clean 欄位

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 交易所標示的事件時間（`E`） | UTC 毫秒 |
| `available_time_ms` | 我們收到的時間 | UTC 毫秒 |
| `trade_time_ms` | 該委託的成交時間（`o.T`） | UTC 毫秒 |
| `symbol` | 合約 | — |
| `side` | 強平單的方向：`SELL` = 多單被強平（賣出平倉）；`BUY` = 空單被強平（買入平倉） | — |
| `order_type` / `time_in_force` | 委託類型 / 有效方式（通常 `LIMIT` / `IOC`） | — |
| `orig_qty` | 委託數量 | 幣 |
| `price` | 委託價（破產價） | USDT |
| `avg_price` | 平均成交價 | USDT |
| `order_status` | 委託狀態（如 `FILLED`） | — |
| `last_filled_qty` / `cum_filled_qty` | 最後一筆成交量 / 累計成交量 | 幣 |

## 可得時間的定義
`available_time_ms` = 我們收到該則 WebSocket 訊息的時間。

## 已知問題
- **來源本身不完整（幣安官方說明）**：每個合約**每 1 秒只推送最新的一筆**強平。行情劇烈時一秒內的其他強平完全看不到。因此本資料會**低估**強平的筆數與金額，劇烈行情時低估最嚴重。需求表已知此限制，仍照錄。
- 沒有任何免費來源可以補齊。
- 沒有強平是正常的，可能連續數小時沒有資料。所以這項的健康檢查看的是**連線心跳**（5 分鐘沒回應才通知）；連線正常但 24 小時完全沒有事件時會另外提醒。
- 斷線期間的強平**無法補抓**（缺口清單會記錄）。
- `side` 是強平「委託」的方向，與被強平的「倉位」方向相反。
- 尚未用真實資料驗證過欄位。
