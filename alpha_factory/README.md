# alpha_factory｜alpha 工廠（幣安 USDT 永續）

獨立資料夾，依「alpha 工廠總規格 v1（2026-12-12）」實作。沿用 `../composite_model/cm/`（地基 v1.1）的防偷看三項檢查規則、
週區塊抽樣、試驗次數帳本；**不改動地基與任何既有引擎，不下任何單**（影子盤結束前本專案不下真錢單）。

| 位置 | 內容 |
|---|---|
| `結果報告_2026-12-12.md` | **先看這份**：第十四節驗收與第八節歷史重播判定（白話） |
| `實作說明.md` | 規格模糊處的決定（D-01 ～ D-16），含資料來源與資料缺口 |
| `設定/factory.yaml` | 工廠層級設定：宇宙、成本、回看窗（60/90/180）、選拔門檻、資金池、檢查 |
| `設定/families.yaml` | 第一批 12 個家族、經濟邏輯、交易方向、參數格點（126 個變體） |
| `af/data.py` | 站 1 資料層（8 小時 K 線寬表、時間規則） |
| `af/universe.py` | 交易宇宙與三級滑價 |
| `af/signals.py` | 站 3 家族指標 |
| `af/candidates.py` | 候選統一格式、分數 → 目標權重 |
| `af/sim.py` | 站 4 模擬器（回測、影子盤、真錢共用的下單邏輯） |
| `af/shadow.py` | 影子盤模式（資料一根一根進來） |
| `af/checks.py` | 截斷、延遲、打亂三項檢查 |
| `af/replay.py` | 站 5/6 月度選拔、資金池配重、燈號、歷史重播、判定 |
| `af/ledger.py` | 站 2 探索地圖、試驗次數帳本 |
| `run_factory.py` | 歷史重播一鍵執行 |
| `acceptance/run_acceptance.py` | 第十四節六項驗收 |
| `tools/build_panels.py` | 在使用者電腦上把逐幣資料轉成寬表（只讀來源） |
| `data/MANIFEST.json` | 資料檔指紋（資料檔本身不進 git，備份在專案檔案區與使用者電腦 `01_量化交易/alpha_factory/_transfer/`） |
| `output/重播_run1/`、`output/重播_run2/` | 同設定連跑兩次的輸出（逐檔指紋相同） |
| `output/重播_修正前_打亂測試假影/` | 第一次重播（打亂測試有假影，見實作說明 D-08），保留不刪 |
| `output/驗收/` | 驗收結果 |

## 指令（在 `alpha_factory/` 底下）
```
pip install -r ../composite_model/requirements.lock
python run_factory.py output/重播_run1          # 約 6 分鐘（4 核）
python run_factory.py output/重播_run2
python -m acceptance.run_acceptance             # 六項驗收
```

## 每月新考卷（v2，2026-12 起）

每月初（資金費率月檔發佈後，約 3 號以後）：
1. `mkdir -p /home/user/newdata && cd /home/user/newdata && python <repo>/alpha_factory/tools/archive_list.py data/futures/um/monthly/klines/ data/spot/monthly/klines/`
2. `python <repo>/alpha_factory/tools/archive_download.py metrics <上上月> <上月>`（例：1 月初補 12 月 → `2026-11 2026-12`）
3. 先把 `data/*.parquet` 備份到 `data/_舊資料_至<上上月底>/`，再 `python tools/archive_merge.py <上月>`；`銜接檢查.json` 每項 n_bad 必須是 0，否則停下回報。把 `/home/user/newdata/panels/*` 複製進 `data/`，更新 `data/MANIFEST.json`。
4. `設定/factory.yaml` 的 `data_end` 改成本月 1 號、`last_selection` 改成上月 1 號（記在 實作說明.md）。
5. `python run_v2.py output/v2_新考卷_<上月>`，再 `python tools/v2_new_exam.py output/v2_新考卷_<上月>`。
6. 判定只看 2026-12-01 以後；設計二或三條件 A「通過」才照原規格進影子盤。
7. 第六～八批追蹤（2026-12-13 起；先補當月掛單 tools/bookdepth_download.py、現貨 tools/spot_qv_download.py、DeFiLlama tools/defillama_fetch.py、逐筆大單 tools/aggtrades_large.py，腳本內路徑在 /home/user/ 底下要先建好）：`python tools/new_exam_batch6.py`，F07 主動買賣量差＋緩衝帶「通過」才問使用者是否進影子盤（與 v2 同規則）（見 事前登記_第六批_緩衝帶.md、結果報告_新維度_2026-12-13.md）。

8. （另一串 12-17 加入，只記錄不提案）`python tools/llama_chains.py` 更新 data/chain_d1.parquet，再跑 `python tools/new_exam_tracking.py`（N02 投機換手、R03 鏈手續費成長、P01 代幣供給稀釋、T01/T02 協議持有者收入（先跑 `python tools/llama_holders.py` 約 5 分鐘）；P01 先跑 `python tools/coingecko_supply.py 設定/coingecko_代號清單_2026-12.json`，約 80 分鐘、要背景執行）；累積滿 3 個月且「通過」才向使用者提。
