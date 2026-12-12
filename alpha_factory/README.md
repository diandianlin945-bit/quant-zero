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
