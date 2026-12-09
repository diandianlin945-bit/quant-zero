"""固定參數。全部來自事前登記規格（00_事前登記規格.md）與實作說明（01_實作說明.md）。
跑出結果後不得更動。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # 下載的原始壓縮檔（不進版本庫）
OUT_DIR = ROOT / "output"

SYMBOL = "BTCUSDT"
FIRST_MONTH = "2020-01"
LAST_MONTH = "2026-11"

# 時間一律 UTC，並以「K 線收盤時刻」當作索引（= 可以做決定的時刻）
DATA_START = "2020-01-01 01:00"     # 第一根 K 線（00:00 開盤）的收盤時刻
DATA_END = "2026-12-01 00:00"       # 最後一根 K 線（11/30 23:00 開盤）的收盤時刻
DEV_LAST_DECISION = "2024-12-31 23:00"   # 開發期最後一個決定時刻（其結果落在 23:00~24:00 那根 K 線）
DEV_DATA_CUTOFF = "2025-01-01 00:00"     # 開發階段允許讀到的最後一根 K 線收盤時刻
TEST_FIRST_DECISION = "2025-01-01 00:00"
TEST_LAST_DECISION = "2026-11-30 23:00"

# 特徵視窗（小時）
W_TREND = 72
W_SHORT = 24
W_LONG = 720            # 30 天
W_FUND = 168            # 7 天
W_RANK = 4320           # 180 天
MIN_TRAIN = 4320        # 第一次訓練前至少要有 180 天的有效特徵

FEATURES = ["trend", "vol24", "volchg", "fund7", "volheat"]

# 打法
FEE = 0.0005            # 單邊 0.05%，依部位變動量計
HOURS_PER_YEAR = 24 * 365

# 模型
HMM_MAIN, HMM_SENS = 3, (2, 4)
GMM_MAIN, GMM_SENS = 4, (3, 5)
N_SEEDS = 3             # 每次重訓的隨機起點數
MODEL_SEED = 20261210

# 統計
N_BOOT = 10000
BOOT_SEED = 20261210
MIN_DAYS_PER_STATE = 20   # 尺 A：一個狀態至少要在這麼多個不同日子出現過，才納入成對比較
MIN_DURATION_MEDIAN = 6   # 小時
FWD = 24                  # 尺 A 的「接下來 24 小時」
