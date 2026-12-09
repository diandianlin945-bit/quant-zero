# Hyperliquid 鏈上永續市場概況（`hyperliquid_overview`）

## 這是什麼
去中心化交易所 Hyperliquid 上**每一個永續合約市場**的未平倉量、資金費率、價格。每小時一次。（個別大戶名單是之後的階段，這裡沒有。）

## 來源
Hyperliquid 公開 API（免金鑰）：`POST https://api.hyperliquid.xyz/info`，內容 `{"type":"metaAndAssetCtxs"}`
每小時的 :00:05 抓一次。

## clean 欄位（每次抓取 × 每個市場一列）

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 我們收到回應的時間（**來源沒有提供資料時間**） | UTC 毫秒 |
| `available_time_ms` | 同上 | UTC 毫秒 |
| `coin` | 市場名稱（BTC、ETH…） | — |
| `open_interest` | 未平倉量 | 幣 |
| `open_interest_usd` | 未平倉量 × 標記價格（程式算的） | 美元 |
| `funding` | 當下的資金費率 | 每小時的比率（0.0000125 = 每小時 0.00125%）；Hyperliquid 每小時結算一次 |
| `premium` | 永續價格相對預言機價格的溢價 | 比率 |
| `mark_px` / `oracle_px` / `mid_px` | 標記價格 / 預言機價格 / 中間價 | 美元 |
| `prev_day_px` | 24 小時前價格 | 美元 |
| `day_ntl_vlm` | 24 小時成交金額 | 美元 |
| `max_leverage` | 該市場最高槓桿 | 倍 |
| `is_delisted` | 是否已下架 | 是 / 否 |

**全市場未平倉量** = 同一次抓取中所有市場的 `open_interest_usd` 加總。
**全市場資金費率**沒有單一官方數字；可用未平倉量加權平均，或只看 BTC、ETH。

## 可得時間的定義
`available_time_ms` = 我們收到回應的時間。

## 已知問題
- **沒有資料時間戳**，`event_time_ms` 用收到時間。
- 資金費率的單位是**每小時**，和幣安（每 8 小時）不同，比較前要換算。
- 每小時取樣一次的當下值，不是該小時的平均。
- 只涵蓋 Hyperliquid 預設的永續市場，**不含**第三方部署的市場（HIP-3）。
- `open_interest` 是單邊數量；不同交易所對未平倉量的算法可能不同，跨所比較請留意。
- 已下架的市場仍可能出現在清單中（`is_delisted`）。
- 尚未用真實資料驗證過欄位（`funding` 的單位尤其需要確認）。
