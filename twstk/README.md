# twstk：台股小資現股線・F1 紙上前推（交接第 2 版）

**這一階段完全不下真單**：永豐只用模擬環境登入、只讀行情與合約資料；
程式裡沒有任何下單或啟用憑證的呼叫（`tests/test_infra.py` 會檢查），連線物件上的下單函式也被換成會報錯的版本。

## 五個步驟對應的指令

| 交接步驟 | 指令 | 排程（台灣時間） |
|---|---|---|
| 1. 日線歷史（2014 起、含下市股、除權息/減資） | `python -m twstk hourly` | 每小時 :05，抓完自動跳過 |
| 4. 月營收下載（2013 起） | 同上（第 1 步抓完接著抓） | 同上 |
| 2. 用新資料重跑 F1（一次） | 同上自動跑；或手動 `python -m twstk step2` | 只在 14:30–07:30 跑 |
| 4. G1／G1b／G1c 研究區檢定（一次，不開保留區） | 同上自動跑；或手動 `python -m twstk step4` | 只在 14:30–07:30 跑 |
| 5. 早盤：每檔「可否現股當沖先賣」狀態 | `python -m twstk record` | 週一～五 08:50 |
| 3. 早盤：開盤價、09:10 零股撮合價、零股買賣價差 | 同上 | 08:50–09:25 |
| 3+5. 收盤：更新 → 當沖候選紀錄 → 結算 → 明日名單 → Telegram | `python -m twstk daily` | 週一～五 15:30 |

其他：`check`（列出找到哪些金鑰檔的「欄位名稱」與進度，不印值）、`status`（紙上損益與當沖觀察摘要）、`test-tg`。

## 部署（在 VPS 上，避開 08:00–08:30）

```bash
git clone -q -b claude/twstk-f1-paper-trading-ks6u4y https://github.com/diandianlin945-bit/quant-zero.git ~/twstk/app
bash ~/twstk/app/twstk/deploy/setup_vps.sh          # 建 venv、裝套件、找 Telegram 設定、跑測試、顯示排程（不安裝）
```

然後：
1. 原始 F1 程式（第 0 輪程式備份）原封不動拆到 `~/twstk/private/`：
   `python3 ~/twstk/app/twstk/deploy/extract_backup.py <備份檔>`。此 repo 是公開的，F1 程式與研究數字不進 git。
   第 2 步開始前會逐行核對特徵、模型參數、選股規則、成本，與交接不符就停。
2. 建立 `~/twstk/private/reference.json`（研究線參考數字）：`{"research": {"net_bps": …, "t": …}, "holdout": {…}}`。
3. Telegram 沿用既有機器人：`deploy/find_telegram.py` 只用「讀」的方式在 `/opt/quant9`、`~/twf` 找 bot token 與 chat id，
   複製到 `~/twstk/tg.env`（chmod 600）；原處不寫、不改。找到多組時用 `--pick N` 指定。
4. `bash ~/twstk/app/twstk/deploy/setup_vps.sh --cron` 安裝排程。只新增/替換 `# >>> twstk` 區塊，其他排程（如 quant9）一字不動，
   原 crontab 先備份到 `~/twstk/state/`。

金鑰只從 VPS 上既有的 `~/.finmind.env`、`~/.sj.env` 讀取，不經過任何聊天，也不寫進 log。

## 資料怎麼來

- **歷史**：FinMind `TaiwanStockPrice`（每檔一次 2014-01 至今）、`TaiwanStockInfo` + `TaiwanStockDelisting`（含下市股）、
  除權息結果／減資／分割／面額變更。每小時最多 500 次（免費上限 600），每 100 次查一次帳號用量。
- **月營收**：FinMind `TaiwanStockMonthRevenue`，同一批股票，2013-01 起。
- **每日**：證交所「每日收盤行情」＋櫃買「上櫃股票行情」兩個官方檔。參考價 = 收盤 − 漲跌；與前一日收盤不同即記為除權息/減資事件。
- **還原價**：事件日因子 = 參考價 ÷ 前一日收盤，往回連乘（最新價 = 實際價）。

## 規則（全部沿用原始 core.py／ml.py／evalml.py，不改）

- F1：可交易＝近 20 日成交金額中位數 ≥ 2,000 萬且股價 ≥ 5；每天取預測最高 5 檔，隔日開盤買、抱 5 日、開盤賣；
  開盤漲幅 ≥ 9.5% 跳過；出場日開盤跌停順延（最多 5 天）；來回成本 0.67%。每年用「訓練到去年底」的模型（新年第一個晚上自動重訓）。
- 紙上每筆記三種損益：開盤進場（→開盤出）、09:10 零股第一次撮合進場（→零股出）、進場日收盤價（→出場日收盤）。
  所有原始價格都留在 `~/twstk/paper/trades.csv`，其他組合可事後重算。
- 第 4 步：次月 11 日（含）之後第一個交易日收盤才知道、隔日開盤進場、抱 20 日；只跑研究區 2015～2024-06，保留區不開；
  另算與 F1 的月超額相關係數，過關者做「F1 各半」組合試算。
- 第 5 步：前一日收漲停、股價 ≤ 50、近 20 日成交金額中位數 ≥ 5,000 萬的股票，記錄可否先賣、開盤、收盤、是否鎖漲停到收盤。只記錄，不交易。

## 回報節點

第 1、2、4 步完成各一次（Telegram＋`~/twstk/reports/`）；紙上前推滿 20 個交易日（期中檢查）與 60 個交易日（真錢門檻）各一次。

## 停止條件（寫入 `~/twstk/STOP`、發 Telegram、所有排程暫停；人工刪檔才恢復）

1. 需要付費、CA 憑證、或可能送出真單 → 程式不提供這些路徑；FinMind 若某資料要付費就停。
2. FinMind 402／超量／任何警告字樣、永豐流量剩不到 20% → 停。
3. 除了 Telegram 設定的唯讀複製，不讀寫 `/opt/quant9`、`~/twf`。
4. 第 2 步淨利為負、與參考差超過 35%、t 不到參考一半、或沒有參考數字 → 停，等人看報告。
5. 找不到金鑰檔 → 停，不在聊天中索取。

重的計算（第 2、4 步、年度重訓）降低優先權、只在 14:30–07:30 跑，並先檢查可用記憶體，不夠就停，不和 quant9 搶資源。

## 開發

```bash
python -m pytest -q tests     # 全部離線，不連網
TWSTK_TEST_PRIVATE=<放原始 core.py/ml.py 的資料夾> python -m pytest -q tests   # 另跑原始 F1 程式的整條流程
```
