#!/usr/bin/env bash
# Install the composite_model recorder on a Linux VPS (systemd).
#
#   sudo bash deploy/install.sh            # install only - starts NOTHING
#   sudo bash deploy/install.sh --start    # install, then enable + start service and timers
#   sudo bash deploy/install.sh --data-dir /mnt/bigdisk/composite-recorder
#
# What it touches (and nothing else):
#   /opt/composite-recorder        program + its own Python virtualenv
#   /etc/composite-recorder        config.yaml and recorder.env (kept if they already exist)
#   /var/lib/composite-recorder    data directory (or --data-dir)
#   /etc/systemd/system/composite-recorder*.service|.timer
#   a system user "qzrecorder" without login shell
# It does not install system packages, does not change the firewall and does not
# restart or modify any other service.
set -euo pipefail

APP_DIR=/opt/composite-recorder
ETC_DIR=/etc/composite-recorder
DATA_DIR=/var/lib/composite-recorder
SVC_USER=qzrecorder
START=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --start) START=1; shift ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ $EUID -eq 0 ]] || { echo "請用 sudo 執行（需要 root 權限）。" >&2; exit 1; }
command -v systemctl >/dev/null || { echo "這台機器沒有 systemd，無法使用此安裝腳本。" >&2; exit 1; }
PY="$(command -v python3 || true)"
[[ -n "$PY" ]] || { echo "找不到 python3。請先安裝 Python 3.10 以上。" >&2; exit 1; }
"$PY" - <<'PYEOF' || { echo "Python 版本需 3.10 以上，且需要 venv 模組（Debian/Ubuntu: apt install python3-venv）。" >&2; exit 1; }
import sys, importlib.util
sys.exit(0 if sys.version_info >= (3, 10) and importlib.util.find_spec("venv") and importlib.util.find_spec("ensurepip") else 1)
PYEOF

echo "[1/6] 建立專用帳號 $SVC_USER（不能登入）"
id -u "$SVC_USER" >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin "$SVC_USER"

echo "[2/6] 複製程式到 $APP_DIR"
install -d -m 0755 "$APP_DIR"
rm -rf "$APP_DIR/qz_recorder" "$APP_DIR/scripts" "$APP_DIR/deploy" "$APP_DIR/資料說明"
cp -r "$SRC_DIR/qz_recorder" "$SRC_DIR/scripts" "$SRC_DIR/deploy" "$SRC_DIR/資料說明" "$APP_DIR/"
cp "$SRC_DIR/requirements.txt" "$SRC_DIR/README.md" "$SRC_DIR/查證報告.md" "$SRC_DIR/容量與資源估算.md" "$APP_DIR/" 2>/dev/null || true
cp "$SRC_DIR/config.yaml" "$APP_DIR/config.default.yaml"
find "$APP_DIR" -name __pycache__ -type d -prune -exec rm -rf {} +

echo "[3/6] 建立獨立的 Python 環境並安裝相依套件（不影響系統其他 Python 程式）"
[[ -x "$APP_DIR/venv/bin/python" ]] || "$PY" -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/python" -m pip install --quiet --upgrade pip
"$APP_DIR/venv/bin/python" -m pip install --quiet -r "$APP_DIR/requirements.txt"

echo "[4/6] 設定檔 $ETC_DIR（已存在就保留你的版本）"
install -d -m 0750 -o root -g "$SVC_USER" "$ETC_DIR"
if [[ ! -f "$ETC_DIR/config.yaml" ]]; then
  sed "s|^data_dir:.*|data_dir: $DATA_DIR|" "$SRC_DIR/config.yaml" > "$ETC_DIR/config.yaml"
  chown root:"$SVC_USER" "$ETC_DIR/config.yaml"; chmod 0640 "$ETC_DIR/config.yaml"
fi
if [[ ! -f "$ETC_DIR/recorder.env" ]]; then
  install -m 0640 -o root -g "$SVC_USER" "$SRC_DIR/deploy/recorder.env.example" "$ETC_DIR/recorder.env"
fi

echo "[5/6] 資料夾 $DATA_DIR"
install -d -m 0750 -o "$SVC_USER" -g "$SVC_USER" "$DATA_DIR"

echo "[6/6] 安裝 systemd 服務（尚未啟動）"
for f in composite-recorder.service composite-recorder-selfcheck.service composite-recorder-selfcheck.timer \
         composite-recorder-daily.service composite-recorder-daily.timer; do
  sed "s|/var/lib/composite-recorder|$DATA_DIR|g" "$SRC_DIR/deploy/$f" > "/etc/systemd/system/$f"
  chmod 0644 "/etc/systemd/system/$f"
done
systemctl daemon-reload

if [[ $START -eq 1 ]]; then
  systemctl enable --now composite-recorder.service composite-recorder-selfcheck.timer composite-recorder-daily.timer
  echo "已啟動。查看狀態： sudo -u $SVC_USER $APP_DIR/venv/bin/python -m qz_recorder status --config $ETC_DIR/config.yaml"
else
  cat <<MSG

安裝完成，尚未啟動任何東西。建議順序：
  1) 連線預檢（確認這台 VPS 連得到每個資料來源）：
       sudo -u $SVC_USER $APP_DIR/venv/bin/python $APP_DIR/scripts/preflight_check.py --config $ETC_DIR/config.yaml
  2) 啟動（之後開機會自動啟動、當機會自動重啟）：
       sudo systemctl enable --now composite-recorder.service composite-recorder-selfcheck.timer composite-recorder-daily.timer
  3) 檢查健康狀態：
       sudo -u $SVC_USER $APP_DIR/venv/bin/python -m qz_recorder status --config $ETC_DIR/config.yaml
MSG
fi
