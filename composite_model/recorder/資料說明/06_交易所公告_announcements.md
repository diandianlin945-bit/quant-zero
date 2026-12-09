# 交易所公告（`announcements`）

## 這是什麼
幣安與 OKX 的官方公告（上幣、下架、規則調整、維護…）：標題、內文、連結。每 1 分鐘檢查一次有沒有新公告。

## 來源

| `source` | 來源 | 性質 |
|---|---|---|
| `okx` | `GET https://www.okx.com/api/v5/support/announcements`（清單：標題、連結、發布時間）；內文另外從連結的網頁抓 | 清單是**官方公開 API**；內文是抓網頁（盡力而為） |
| `binance` | `https://www.binance.com/bapi/apex/v1/public/apex/cms/article/list/query`（清單）與 `…/detail/query`（內文） | **非官方**：幣安沒有免帳號的官方公告 API，這是它網站自己用的介面，無文件、可能被擋、隨時可能改 |

## clean 欄位（每則新公告一列）

| 欄位 | 意思 | 單位 |
|---|---|---|
| `event_time_ms` | **我們第一次在清單上看到這則公告**的時間 | UTC 毫秒 |
| `available_time_ms` | 同上（公告一律用我們的收到時間） | UTC 毫秒 |
| `body_available_time_ms` | 我們抓到內文的時間（通常晚不到 1 秒；沒抓到則為空） | UTC 毫秒 |
| `claimed_publish_time_ms` | 交易所**自己寫的**發布時間（僅供參考，**不可用來對齊**） | UTC 毫秒 |
| `prev_poll_time_ms` | 上一次成功檢查清單的時間 → 公告是在這個時間與 `available_time_ms` 之間出現的 | UTC 毫秒 |
| `baseline` | 「是」= 程式第一次啟動時清單上就已經有的舊公告，其時間**沒有參考價值** | 是 / 否 |
| `source` | `binance` / `okx` | — |
| `ann_id` | 公告的識別碼（OKX 用連結、幣安用文章編號） | — |
| `category` | 分類（如新幣上線、下架） | — |
| `title` | 標題 | 文字 |
| `url` | 連結 | 網址 |
| `body` | 內文（從原始回應抽出的純文字） | 文字 |
| `body_status` | `ok` / `failed`（抓不到）/ `not_fetched` | — |
| `body_chars` | 內文字數 | 字元 |

## 可得時間的定義
**用我們的收到時間，不用交易所的發布時間。** `available_time_ms` = 我們第一次收到「含有這則公告的清單回應」的時間。因為每分鐘檢查一次，公告真正出現的時間落在 `prev_poll_time_ms` 與 `available_time_ms` 之間（正常情況相差 1 分鐘）。

## 已知問題
- **幣安來源很可能不穩或完全被擋**（網站防火牆）。被擋時不會繞過，只會記入缺口清單。替代方案見 `查證報告.md` 第 6 項，需要 owner 決定。
- **OKX 的 API 不提供內文**。內文來自網頁，可能抓不到（被擋、或內文由瀏覽器動態產生）；抓不到時 `body` 為空、`body_status` 為 `failed`，標題與連結仍有。
- `body` 是從 HTML／JSON「盡力抽取」的文字，可能夾雜少量頁面雜訊或漏掉表格。原始回應完整保存在 raw，抽取方式改良後可重建 clean。
- 中斷期間發布的公告，恢復後才會被看到 → `available_time_ms` 會晚於真實發布時間很多（請對照缺口清單與 `prev_poll_time_ms`）。
- 清單只看第一頁（最新 20 則）。若 1 分鐘內新增超過 20 則（實務上不會），會漏。
- 交易所事後修改公告內容不會被重新抓取（只在第一次看到時抓一次）。
- 語言：英文版公告。
- raw 的特別之處：清單內容與上次完全相同時，只寫一行 `heartbeat`（證明有檢查），不重複儲存整份清單。
- 尚未用真實資料驗證過任何欄位。
