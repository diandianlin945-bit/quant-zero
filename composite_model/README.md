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
| `規格_研究線裁定與狀態層第2輪_2026-12-10.md` | 研究線的裁定、地基勘誤（v1.1）、狀態層第 2 輪規格原文 |
| `地基_版本紀錄.md`、`reports/地基_v1.1_檢查.md`、`reports/修補紀錄.md` | 地基 v1.1：延遲測試新規則、資料修補層、視窗容許缺漏、分鐘級掃描 |
| `experiments/state_r2/` | **狀態層第 2 輪**（逐年前推 2022 ～ 2024；先看 `結果.md`） |
| `experiments/sensor_r3/` | **第 3 輪感測器普查**（20 個特徵逐一檢定；先看 `結果.md`） |
| `experiments/confirm_r4/` | **第 4 輪兩條線索的確認**（換幣重驗、幣與幣之間比；先看 `結果.md`） |
| `experiments/rule_r5/` | **第 5 輪散戶多空比簡單規則**（先看 `結果.md` 與 `凍結文件.md`；期末考未讀） |
| `experiments/holdout_r1/` | **期末考：驗證凍結規則 R1**（已讀取一次，未通過；先看 `結果.md`。不得再讀） |
| `experiments/book_r6/` | **第 6 輪免費訂單簿普查**（先看 `結果.md` 與 `資料來源查證表.md`；期末考未讀） |
| `回報_狀態層第2輪_2026-12-10.md` | 最新一份工程回報 |
| `recorder/` | **第三部分｜資料錄製** |

## 常用指令（在 `composite_model/` 底下）
```
pip install -r requirements.lock
python -m cm.update BTCUSDT 2020-01 2026-11     # 下載 → 清理 → 品質報告
python -m acceptance.run_acceptance              # 地基五項驗收
python -m acceptance.check_v11                   # 地基 v1.1 自我檢查
python -m experiments.state_r2.checks            # 第 2 輪程式核對（只用 2021 年底以前的資料）
python -m experiments.state_r2.run main          # 第 2 輪正式執行（期末考全程上鎖）
python -m experiments.state_r2.report main       # 排成 output/main/結果.md
python -m experiments.sensor_r3.checks           # 第 3 輪程式核對
python -m experiments.sensor_r3.run main         # 第 3 輪正式執行（期末考全程上鎖）
python -m experiments.sensor_r3.report           # 排成結果.md 與圖
python -m experiments.confirm_r4.universe        # 第 4 輪：決定樣本幣名單（加 download 下載其他幣資料）
python -m experiments.confirm_r4.data            # 第 4 輪：清理其他幣資料
python -m experiments.confirm_r4.checks          # 第 4 輪程式核對
python -m experiments.confirm_r4.run main        # 第 4 輪正式執行（期末考全程上鎖）
python -m experiments.confirm_r4.report          # 排成結果.md
python -m experiments.rule_r5.checks            # 第 5 輪程式核對
python -m experiments.rule_r5.run main          # 第 5 輪正式執行（不讀期末考）
python -m experiments.rule_r5.report            # 排成結果.md
```
