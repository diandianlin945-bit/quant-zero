# composite_model｜綜合判斷模型

獨立專案資料夾。不引用、不複製任何既有研究的程式、特徵或結論。只做研究與錄資料，不下任何單。

| 位置 | 內容 |
|---|---|
| `規格_工程交接總規格_2026-12-10.md` | 研究線交付的規格原文 |
| `cm/` | **第一部分｜共用地基**（時間規則、儲存、品質檢查、防偷看檢查、成本模型、評分的尺、期末考上鎖、可重現） |
| `acceptance/`、`reports/地基驗收.md` | 地基五項驗收的程式與報告 |
| `reports/品質報告.md` | 資料品質報告（每次更新資料後自動重跑） |
| `docs/` | 每種資料的說明 |
| `data/raw`、`data/clean`、`data/logs` | 原始資料（永不覆寫）、清理後資料、下載與期末考讀取紀錄 |
| `experiments/state_r1_v2/` | **第二部分｜狀態層第 1 輪（事前登記 v2）** |
| `recorder/` | **第三部分｜資料錄製** |

## 常用指令（在 `composite_model/` 底下）
```
pip install -r requirements.lock
python -m cm.update BTCUSDT 2020-01 2026-11     # 下載 → 清理 → 品質報告
python -m acceptance.run_acceptance              # 地基五項驗收
```
