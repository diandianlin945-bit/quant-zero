# BTC 狀態層｜第 1 輪

獨立實驗資料夾，不引用任何既有研究程式。

- `00_事前登記規格.md`：事前登記的規格（原文）。
- `01_實作說明.md`：規格沒寫死的細節，在看期末考之前定案。
- `結果.md`：一頁結果（期末考跑完後產生）。
- `src/`：程式。`data/`：整理後的原始資料。`output/`：各階段輸出。

重跑方式（在 `src/` 底下）：

```
pip install -r ../requirements.txt
python data.py              # 下載資料（需能連到 data.binance.vision）
python pipeline.py dev      # 開發期：狀態 + 凍結對照表
python pipeline.py rehearsal
python pipeline.py final    # 期末考（只產生一次結果）
python report.py            # 圖與結果表
```
