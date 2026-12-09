# 穩定幣供給（`stablecoin_supply`）

## 這是什麼
各穩定幣（USDT、USDC…）目前的**流通量**。每天一次。

## 來源
DefiLlama 公開 API（免金鑰）：`GET https://stablecoins.llama.fi/stablecoins?includePrices=true`
每天 UTC 00:10 抓一次；程式每次（重新）啟動時也會抓一次。

## clean 欄位（每次抓取 × 每種穩定幣一列）

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 我們收到回應的時間（**來源沒有提供資料時間**） | UTC 毫秒 |
| `available_time_ms` | 同上 | UTC 毫秒 |
| `stablecoin_id` | DefiLlama 的編號 | — |
| `symbol` / `name` | 代號 / 名稱 | — |
| `peg_type` | 錨定對象（`peggedUSD` 美元、`peggedEUR` 歐元…） | — |
| `peg_mechanism` | 錨定機制（法幣儲備、加密資產抵押、演算法…） | — |
| `circulating` | 目前流通量 | **錨定貨幣的單位**（美元穩定幣 ≈ 美元；歐元穩定幣為歐元） |
| `circulating_prev_day` / `_prev_week` / `_prev_month` | DefiLlama 提供的 1 天前 / 1 週前 / 1 個月前流通量 | 同上 |
| `price` | 價格 | 美元 |
| `n_chains` | 發行在幾條鏈上 | 條 |

## 可得時間的定義
`available_time_ms` = 我們收到回應的時間。

## 已知問題
- **沒有資料時間戳**：不知道 DefiLlama 的數字是何時計算的（可能落後數小時）。`event_time_ms` 只能代表「我們看到這個數字的時刻」。
- `circulating_prev_*` 是 DefiLlama 事後回算的值，**可能含事後修正**；要做嚴謹的歷史研究請用我們每天錄下的 `circulating`，不要用這幾欄。
- 需求寫「各主要穩定幣」：這裡存**全部**（依流通量由大到小），使用時自行篩選。
- 不同錨定貨幣的 `circulating` 不能直接相加。
- 各鏈的細項（`chainCirculating`）只保存在 raw，clean 沒有展開。
- DefiLlama 是第三方彙整，個別穩定幣的數字可能有誤或延遲。
- 免費主機有限流（未公布數字）；一天一次遠低於任何合理上限。
- 尚未用真實資料驗證過欄位。
