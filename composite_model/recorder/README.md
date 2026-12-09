# 資料錄製器（composite_model 第 3 部分）

> **目前狀態（請先讀這段）**
> 這套程式**還沒有在真實網路上跑過**。開發環境連不到任何交易所，所以它只在「本機模擬伺服器」上測試過（62 項自動測試全部通過）。
> 真正能不能連上、資料格式對不對、會不會被擋，**要等裝到你的 VPS 上才知道**。第一次上線請照下面的步驟 3 先做「連線預檢」。

---

## 一、它在做什麼（白話）

有些市場資料「過了就沒了」，網路上查不到免費的歷史紀錄。這支程式的工作就是**從現在開始，一直把這些資料存下來**。

- **只錄不交易**：程式裡沒有任何下單功能，也不需要任何有交易權限的金鑰。A 階段完全不需要帳號。
- **每一筆都記下「我們收到的時間」**：之後做研究時，才不會不小心用到「當時其實還不知道」的資料。
- **原始資料原封不動保存**，絕不覆寫；整理過的資料另外存，隨時可以從原始資料重做。
- **斷線會自己重連**，並把每一段沒錄到的時間記進「缺口清單」。
- **當機會自己重啟**；每小時自我檢查；每天產生摘要；磁碟快滿會通知你。
- **不影響 VPS 上其他服務**：有記憶體、CPU 上限，只能寫自己的資料夾。

### 會錄的 8 種資料（A 階段，BTCUSDT 與 ETHUSDT）

| # | 資料 | 來源 | 頻率 | 說明文件 |
|---|---|---|---|---|
| 1 | 掛單簿（買賣各前 20 檔） | 幣安合約 公開 WebSocket | 每 10 秒 1 張 | `資料說明/01_…` |
| 2 | 未平倉量 | 幣安合約 公開 REST | 每 1 分鐘 | `資料說明/02_…` |
| 3 | 多空比（大戶帳戶、大戶持倉、全體） | 幣安合約 公開 REST | 每 5 分鐘 | `資料說明/03_…` |
| 4 | 強平（爆倉單） | 幣安合約 公開 WebSocket | 即時 | `資料說明/04_…` |
| 5 | 第二家交易所未平倉量 | OKX 公開 REST | 每 1 分鐘 | `資料說明/05_…` |
| 6 | 交易所公告 | 幣安、OKX | 每 1 分鐘 | `資料說明/06_…` |
| 7 | 穩定幣供給 | DefiLlama 公開 API | 每天 | `資料說明/07_…` |
| 8 | 鏈上永續市場概況 | Hyperliquid 公開 API | 每 1 小時 | `資料說明/08_…` |

和原始需求表**不一致的地方**（都已處理或已提出替代方案，詳見 [`查證報告.md`](查證報告.md)）：

1. 幣安合約的 WebSocket 網址在 2026 年 4 月改版，舊網址已停用 → 程式已改用新網址。
2. 幣安**沒有**官方、免帳號的公告 API → 目前用「非官方」網頁端點盡力而為，很可能被擋；需要你做決定（見第七節）。
3. OKX 公告 API 只給標題和連結、**不給內文** → 內文改從連結的網頁抓（盡力而為）。
4. 幣安合約在部分國家被封鎖 → VPS 的所在地很重要（預檢會告訴你）。

---

## 二、部署步驟（在你的 VPS 上，照順序做）

需要：Linux、systemd、Python 3.10 以上（Debian/Ubuntu 另需 `python3-venv`）。全程不會動到 VPS 上其他服務。

**步驟 1｜把這個資料夾放到 VPS 上**
把整個 `recorder` 資料夾複製到 VPS（例如用 `scp -r` 或 `git clone`），然後進到該資料夾。

**步驟 2｜安裝（只安裝，不會啟動任何東西）**
```bash
sudo bash deploy/install.sh
```
它會：建立專用帳號 `qzrecorder`、把程式放到 `/opt/composite-recorder`、建立獨立的 Python 環境、把設定放到 `/etc/composite-recorder`、建立資料夾 `/var/lib/composite-recorder`、註冊 systemd 服務。
想把資料放在別顆硬碟：`sudo bash deploy/install.sh --data-dir /你的路徑`

**步驟 3｜連線預檢（最重要的一步）**
```bash
sudo -u qzrecorder /opt/composite-recorder/venv/bin/python /opt/composite-recorder/scripts/preflight_check.py --config /etc/composite-recorder/config.yaml
```
畫面會逐項顯示每個資料來源是「正常」「被地區限制」「被網站防火牆擋下」還是「連不到」，並檢查時鐘、磁碟、記憶體。
**請把整段輸出存下來**。有項目不正常也可以先啟動（正常的來源照樣錄），但請把輸出交給工程師。

**步驟 4｜（可選）設定手機通知**
編輯 `/etc/composite-recorder/recorder.env`，填入 Telegram 或 Webhook 的資料（檔案內有說明）。不填也可以，通知一樣會寫進日誌檔。
測試通知：
```bash
cd /opt/composite-recorder && sudo -u qzrecorder venv/bin/python -m qz_recorder test-notify --config /etc/composite-recorder/config.yaml --env-file /etc/composite-recorder/recorder.env
```
畫面會顯示每個管道是 `ok` 還是 `failed`。

**步驟 5｜啟動**
```bash
sudo systemctl enable --now composite-recorder.service composite-recorder-selfcheck.timer composite-recorder-daily.timer
```
之後開機會自動啟動，當機 5 秒後自動重啟。

**步驟 6｜確認健康**（見下一節）

---

## 三、怎麼確認它健康

**一個指令看全部：**
```bash
cd /opt/composite-recorder && sudo -u qzrecorder venv/bin/python -m qz_recorder status --config /etc/composite-recorder/config.yaml
```
你會看到每種資料「上一筆在多久以前」和「正常／【過期】」。最後一行寫「整體判定：全部正常」就沒事。

其他可以看的地方：

| 想知道 | 看哪裡 |
|---|---|
| 程式有沒有在跑、重啟過幾次 | `systemctl status composite-recorder` |
| 即時日誌 | `journalctl -u composite-recorder -f` |
| 所有通知的紀錄 | `/var/lib/composite-recorder/logs/notifications.jsonl` |
| 缺口清單（哪段時間沒錄到） | `/var/lib/composite-recorder/logs/gaps.jsonl` |
| 每日摘要 | `/var/lib/composite-recorder/logs/daily_summary/日期.json` |
| 每小時自我檢查紀錄 | `/var/lib/composite-recorder/logs/selfcheck.jsonl` |
| 每次執行的紀錄（時間、筆數、缺口數） | `/var/lib/composite-recorder/logs/runs.jsonl` |

---

## 四、你會收到哪些通知

| 什麼時候 | 內容 |
|---|---|
| 程式每次啟動（含當機後自動重啟） | 「錄製程式已啟動」 |
| 每小時自我檢查發現某種資料**超過頻率的 5 倍**沒有新資料 | 列出是哪幾種、多久沒資料 |
| 問題恢復 | 「已恢復正常」 |
| 主程式沒有在更新狀態（可能已停止） | 嚴重等級 |
| 磁碟使用率超過 70%（90% 為嚴重） | 目前使用率 |
| 每天一次 | 每日摘要：各資料筆數、缺口數、磁碟用量 |

例：掛單簿每 10 秒一筆 → 超過 50 秒沒有就通知；未平倉量每分鐘 → 超過 5 分鐘；穩定幣每天 → 超過 5 天。
強平比較特別（可能幾小時都沒有爆倉單），所以改看「連線心跳」：超過 5 分鐘沒有心跳回應才通知；另外連線正常但 24 小時完全沒有任何強平，也會提醒你確認。

---

## 五、資料放在哪裡

全部都在專用資料夾 `/var/lib/composite-recorder/`：

```
raw/    原始資料：<資料類型>/<合約或來源>/<日期>.jsonl（當天）或 .jsonl.zst（前一天起已壓縮）
clean/  整理後資料：<資料類型>/<日期>.parquet（zstd 壓縮，可隨時由 raw 重建）
logs/   缺口清單、每日摘要、通知紀錄、自我檢查紀錄、執行紀錄、驗收報告
state/  程式自己的狀態（非資料）
```

- 所有時間都是 **UTC、毫秒、整數**。
- 每筆資料有兩個時間：`event_time_ms`（資料描述的時間）與 `available_time_ms`（我們最早能拿到的時間＝我們收到的時間）。公告一律用**我們收到的時間**，不用交易所寫的發布時間。
- 每天 UTC 00:20 左右：把前一天的 raw 壓縮（壓縮後逐位元組比對無誤才刪除未壓縮檔）、建立 clean、寫每日摘要、檢查磁碟。
- 從 raw 重建 clean：`venv/bin/python -m qz_recorder rebuild-clean --config /etc/composite-recorder/config.yaml`

預估用量見 [`容量與資源估算.md`](容量與資源估算.md)：約 **每天 10 MB、每年 3.7 GB**；常駐記憶體約 **40–80 MB**（上限 300 MB）；CPU 遠低於 1 顆核心的 1%（上限 25%）。**這些是用模擬資料量出來的估計值，上線後請用驗收報告的實測值取代。**

---

## 六、驗收四項怎麼做（都在 VPS 上）

| 驗收項目 | 怎麼做 | 證據在哪 |
|---|---|---|
| ① 連續跑 72 小時 | 啟動後放著跑滿 72 小時，執行 `sudo -u qzrecorder /opt/composite-recorder/venv/bin/python /opt/composite-recorder/scripts/acceptance_report.py --config /etc/composite-recorder/config.yaml` | 報告含缺口清單、每日摘要、啟動次數；存到 `logs/acceptance/` |
| ② 故意斷網 5 分鐘 | `sudo bash /opt/composite-recorder/scripts/network_cut_test.sh`（只切斷錄製程式自己的網路，其他服務不受影響；結束時自動恢復） | 腳本最後印出每種資料的缺口起訖與「通過／未通過」 |
| ③ 隨機抽 10 張掛單簿交叉核對 | `…/scripts/orderbook_crosscheck.py --config …`（過去的快照）以及加 `--mode live`（即時比對） | 表格與判定，存到 `logs/acceptance/` |
| ④ 實際磁碟成長與資源用量 | 同 ① 的報告（第 4、5 節） | 同上 |

關於 ③「與其他來源交叉核對」實際上能做到什麼：**沒有任何免費來源提供「過去某一刻的完整掛單簿」**，所以無法把過去某張快照的每一檔數量拿去別處對答案。做得到的是：
(a) 過去任一張快照 → 對照幣安與 OKX 該分鐘的成交 K 線，確認價格與時間吻合；
(b) 即時模式 → 快照剛存下的瞬間去抓幣安 REST 掛單簿，比對最佳買賣價與 20 檔中有幾檔相同（兩者相隔零點幾秒，有小差異屬正常）。

---

## 七、需要你決定的事

1. **VPS 放在哪個國家？** 幣安合約在部分國家／機房被封鎖（開發環境所在地就被擋，回應 HTTP 451）。步驟 3 的預檢會直接告訴你這台行不行。不行的話：換一台其他地區的 VPS，或先只錄非幣安的來源。
2. **通知要送到哪裡？** Telegram、Slack/Discord 之類的 Webhook，或暫時只寫日誌檔。
3. **幣安公告怎麼辦？**（幣安沒有官方免帳號 API）
   - (a) 維持現狀：用非官方網頁端點，能抓就抓，被擋就記缺口（預設）；
   - (b) 你開一個幣安帳號、建立**所有權限都關閉**的唯讀金鑰，改用幣安官方公告推播（需再開發，屬 B 階段）；
   - (c) 先只錄 OKX 公告。
4. **資料夾放哪、留多少空間？** 建議預留 20 GB 以上。
5. **資源上限是否合適？** 預設：記憶體上限 300 MB、CPU 上限 1 顆核心的 25%。每日整理工作一天一次，瞬間會用到約 270 MB、持續數秒（上限 600 MB）。如果你的 VPS 記憶體很小（1 GB 以下），請告知。
6. **VPS 流量是否計費？** 掛單簿串流每月約 14 GB 下載流量（交易所每 0.5 秒推一次，無法調慢）。若流量吃緊，可改成每 10 秒用 REST 查一次（約少 20 倍），但那就不是需求表寫的 WebSocket 了。
7. **要不要異地備份？** 資料只存在這一台 VPS 上，硬碟壞了就沒了。
8. **B 階段**：選哪一家新聞聚合 API、FRED 金鑰、X 帳號固定名單與 Grok 每月預算上限。

---

## 八、停止與移除

```bash
sudo systemctl stop composite-recorder            # 暫停（重開機後仍會自動啟動）
sudo bash deploy/uninstall.sh                     # 移除程式與服務；資料與設定「保留」
sudo bash deploy/uninstall.sh --purge-data        # 連資料一起刪（會要求輸入 DELETE 確認）
```

---

## 九、工程細節（給工程師）

### 架構

```
qz_recorder/
  app.py            常駐主程式：啟動所有 collector、監督（單一 collector 例外不影響其他）、寫 status.json / runs.jsonl
  collectors/
    base.py         共同介面：Collector / PollingCollector（對齊牆上時鐘輪詢）/ WebSocketCollector（指數退避重連）
    binance_ws.py   掛單簿（保留最新一則，每 10 秒落盤）、強平
    rest_sources.py 幣安 OI、多空比；OKX OI；DefiLlama；Hyperliquid
    announcements.py OKX（官方）、幣安（非官方）公告：清單去重 + 新公告內文
    bstage.py       B 階段接口（僅 TODO，不發任何真實請求）
  storage.py        RawWriter（只追加）、GapLog / GapTracker、讀 raw（含 .zst）
  clean.py          raw → Parquet 的轉換與 schema（決定性：同樣 raw 產生位元組相同的檔案）
  maintenance.py    每日工作：clean、壓縮（驗證後才刪）、每日摘要、磁碟檢查
  monitor.py        每小時自我檢查（> 5× 頻率即通知）、status 指令
  notifier.py       通知：一律寫本地日誌；Telegram / Webhook 由環境變數開啟
  acceptance.py / crosscheck.py   驗收工具
deploy/             systemd 單元（主服務 + 每小時自檢 timer + 每日 timer）、install / uninstall
scripts/            preflight_check、acceptance_report、orderbook_crosscheck、network_cut_test、measure_mock_run
tests/              mock_servers.py（本機模擬全部來源）+ 62 項測試
```

三個獨立行程：常駐錄製（只載入 aiohttp + PyYAML，RSS 約 41 MB）、每小時自檢（獨立行程，主程式掛了也能報警）、每日工作（才載入 pyarrow）。

### raw 格式

每行一個 JSON：`{"recv_time_ms": 整數, "kind": "data|list|heartbeat|detail", "meta": {...}, "raw": "收到的文字，一字不改"}`。
檔案只以 append 模式開啟；每行寫完立刻 flush，最多每 10 秒 fsync 一次。壓縮目標以「獨占建立」方式產生，已存在則改名為 `.part2`，永不覆寫。

### 缺口語意

- WebSocket：`start_ms` = 斷線前最後一則訊息（或心跳）的時間；`end_ms` = 重連後第一則資料（強平為連線恢復的時間）。
- REST：`start_ms` = 上一次成功輪詢；`end_ms` = 下一次成功輪詢。
- 程式重啟：停機期間記為 `process_restart` 缺口；當機時尚未關閉的缺口會由下一次啟動接續（同一個 gap_id）。
- `gaps.jsonl` 只追加：`open` 事件在偵測到的當下寫入，`close` 事件含完整起訖。

### 重要設計取捨

- 掛單簿使用 `@depth20@500ms`（每則訊息即完整前 20 檔），不需本地維護增量簿；每 10 秒把「最新一則」原樣落盤。若最新一則超過 3 秒舊就跳過，不捏造。
- 連線還在但 15 秒沒資料 → 主動重連並記缺口（幣安停用的舊網址正是「連得上但沒資料」）。
- 多空比每次抓最近 12 根，clean 只保留每根「第一次被我們看到」的時間，並標記之後數值是否變動。
- 公告清單每分鐘輪詢，但內容與上次完全相同時只寫一行 heartbeat（證明有輪詢），避免每天存 1440 份相同清單。
- 幣安公告端點遇到防火牆挑戰（HTTP 202/403）只記缺口，不做任何繞過。

### 跑測試

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # 約 1 分鐘，不需要網路
```

### 尚未驗證（上線後才能確認）

見 [`查證報告.md`](查證報告.md) 最後一節。重點：所有真實端點與資料格式、幣安新 WebSocket 路徑、`install.sh` / `uninstall.sh` / `network_cut_test.sh`（只做過語法檢查，沒有實際執行過）、systemd 資源上限是否生效、真實的磁碟與資源用量。
