# twstk：台股小資現股線・F1 紙上前推

依 2026-12-09 交接文件實作。**這一階段完全不下真單**：永豐只用模擬環境登入、只訂行情；
程式裡沒有任何下單或啟用憑證的呼叫（`tests/test_infra.py` 會檢查），連線物件上的下單函式也被換成會報錯的版本。

## 三個步驟對應的指令

| 交接步驟 | 指令 | 排程（台灣時間） |
|---|---|---|
| 1. 歷史資料（2014 起、含下市股、除權息/減資） | `python -m twstk history` | 每小時 :05 續抓，完成後自動跳過 |
| 2. 用新資料重跑 F1（一次） | `python -m twstk rerun` | 手動 |
| 3. 每日：更新 → 結算 → 明日名單 → Telegram | `python -m twstk daily` | 週一～五 15:30 |
| 3. 早盤：開盤價、09:10 零股撮合價、零股買賣價差 | `python -m twstk record` | 週一～五 08:50–09:25 |

其他：`check`（列出找到哪些金鑰檔的「欄位名稱」與進度，不印值）、`status`（紙上損益摘要）、`test-tg`。

## 部署（在 VPS 上，避開 08:00–08:30）

```bash
git clone -q -b claude/twstk-f1-paper-trading-ks6u4y https://github.com/diandianlin945-bit/quant-zero.git ~/twstk/app
bash ~/twstk/app/twstk/deploy/setup_vps.sh          # 建 venv、裝套件、跑測試、顯示排程（不安裝）
```

然後：
1. 把第 0 輪程式備份裡的 `core.py`、`ml.py` **原封不動**放到 `~/twstk/private/`（此 repo 是公開的，F1 程式與研究數字不進 git）。
2. 依交接文件建立 `~/twstk/private/reference.json`：`{"research": {"net_bps": …, "t": …}, "holdout": {…}}`。
3. Telegram 沿用既有機器人：`~/twstk/tg.env` 放 `TOKEN=…`、`CHAT_ID=…`（chmod 600）。
4. 完成 `twstk/f1_bridge.py` 與原始程式的對接（目前刻意會報錯，避免用替代模型跑）。
5. `bash ~/twstk/app/twstk/deploy/setup_vps.sh --cron` 安裝排程。只會新增/替換 `# >>> twstk` 區塊，其他排程（如 quant9）一字不動，原 crontab 會先備份到 `~/twstk/state/`。

金鑰只從 VPS 上既有的 `~/.finmind.env`、`~/.sj.env` 讀取，不經過任何聊天，也不寫進 log。

## 資料怎麼來

- **歷史**：FinMind `TaiwanStockPrice`（每檔一次 2014-01 至今）、`TaiwanStockInfo` + `TaiwanStockDelisting`（含下市股）、
  除權息結果／減資／分割／面額變更（能整批抓就整批，否則逐檔）。每小時最多 500 次（免費上限 600），
  每 100 次再查一次帳號用量。歷史抓完會在 Telegram 回報並輸出 `reports/qa_jumps.csv`（還原後仍超過漲跌停的可疑跳動）。
- **每日**：證交所「每日收盤行情」＋櫃買「上櫃股票行情」兩個官方檔（每天 2 次請求）。
  參考價 = 收盤 − 漲跌；與前一日收盤不同即記為除權息/減資事件；交易所標 X 的再逐檔向 FinMind 查參考價。
- **還原價**：事件日因子 = 參考價 ÷ 前一日收盤，往回連乘（最新價 = 實際價）。

## 紙上持有規則（與 F1 一致）

訊號日 T 收盤後選 5 檔 → E = 下一個交易日進場 → E 之後第 5 個交易日出場。
開盤漲幅 ≥ 9.5% 跳過；出場日開盤跌停（或沒成交）順延一天。持有期間除權息計入。來回成本 0.67%。
每筆記三種損益：開盤進場（→開盤出）、09:10 零股第一次撮合進場（→零股出）、進場日收盤價（→出場日收盤）。
所有原始價格都留在 `~/twstk/paper/trades.csv`，其他組合可事後重算。

## 停止條件（寫入 `~/twstk/STOP`、發 Telegram、所有排程暫停；人工刪檔才恢復）

1. 需要付費、CA 憑證、或可能送出真單 → 程式不提供這些路徑；FinMind 若某資料要付費會改走免費逐檔，沒有免費路徑就停。
2. FinMind 402／超量／任何警告字樣、永豐流量剩不到 20% → 停。
3. 不讀寫 `/opt/quant9`、`~/twf`。
4. 第 2 步淨利為負、與參考差超過 35%、t 不到參考一半、或沒有參考數字 → 停，等人看報告。
5. 找不到金鑰檔 → 停，不在聊天中索取。

## 開發

```bash
python -m pytest -q tests     # 全部離線，不連網
```
