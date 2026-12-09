# 多空比（`binance_long_short_ratio`）

## 這是什麼
幣安公布的三種多空比例，每 5 分鐘一根：

| `ratio_type` | 意思 |
|---|---|
| `top_account` | **大戶帳戶多空比**：保證金餘額前 20% 的用戶中，淨做多的帳戶比例 ÷ 淨做空的帳戶比例（每個帳戶算一次） |
| `top_position` | **大戶持倉多空比**：同一群大戶的多單持倉占比 ÷ 空單持倉占比 |
| `global_account` | **全體帳戶多空比**：所有用戶中，淨做多帳戶比例 ÷ 淨做空帳戶比例 |

## 來源
幣安合約公開 REST（免帳號），`period=5m`：
- `/futures/data/topLongShortAccountRatio`
- `/futures/data/topLongShortPositionRatio`
- `/futures/data/globalLongShortAccountRatio`

每 5 分鐘（整 5 分後 30 秒）各抓一次，每次取最近 12 根。**幣安只保留最近 30 天**，所以這項不錄就沒了。

## clean 欄位

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | 幣安標示的這一根的時間（原始欄位 `timestamp`） | UTC 毫秒 |
| `available_time_ms` | **我們第一次看到這一根**的時間 | UTC 毫秒 |
| `symbol` | 合約 | — |
| `ratio_type` | 見上表 | — |
| `period` | 週期 | `5m` |
| `long_short_ratio` | 多空比 | 倍數（1.5 = 多方是空方的 1.5 倍） |
| `long_share` / `short_share` | 多方占比 / 空方占比 | 0–1 的比例，兩者相加約為 1 |
| `times_seen` | 這一根在當天被我們抓到幾次 | 次 |
| `value_changed_later` | 之後幾次抓到時數值是否不同 | 是 / 否 |

## 可得時間的定義
每次抓 12 根，同一根會重複出現。clean 只保留**第一次出現**的那次，`available_time_ms` = 那次回應的收到時間。因為 5 分鐘才抓一次，真正的公布時間可能比這早最多 5 分鐘（保守、不會造成偷看未來）。

## 已知問題
- 幣安沒有說明 `timestamp` 代表該 5 分鐘的開始還是結束，也沒有說明每根何時公布 → 請一律以 `available_time_ms` 為準。
- 若 `value_changed_later` 為「是」，代表幣安事後改過該根的數值；clean 保留的是我們第一次看到的值，之後的值仍在 raw 裡。
- 程式第一次啟動、或長時間中斷後補回的那幾根，`available_time_ms` 會遠晚於 `event_time_ms`（屬於事後補抓）。
- 「大戶」的定義（前 20%）與計算方式由幣安決定，可能變動。
- 尚未用真實資料驗證過欄位（持倉比端點的欄位名稱尤其需要確認）。
