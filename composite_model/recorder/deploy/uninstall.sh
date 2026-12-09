#!/usr/bin/env bash
# Remove the recorder. By default the recorded DATA and your CONFIG are KEPT.
#
#   sudo bash deploy/uninstall.sh                 # stop + remove program and services, keep data/config
#   sudo bash deploy/uninstall.sh --purge-data    # also delete data, config and the service user (asks first)
set -euo pipefail

APP_DIR=/opt/composite-recorder
ETC_DIR=/etc/composite-recorder
SVC_USER=qzrecorder
PURGE=0
[[ "${1:-}" == "--purge-data" ]] && PURGE=1
[[ $EUID -eq 0 ]] || { echo "請用 sudo 執行。" >&2; exit 1; }

DATA_DIR=/var/lib/composite-recorder
if [[ -f /etc/systemd/system/composite-recorder.service ]]; then
  DATA_DIR="$(sed -n 's/^ReadWritePaths=//p' /etc/systemd/system/composite-recorder.service | head -n1)"
fi

UNITS=(composite-recorder.service composite-recorder-selfcheck.timer composite-recorder-daily.timer
       composite-recorder-selfcheck.service composite-recorder-daily.service)
for u in "${UNITS[@]}"; do
  systemctl disable --now "$u" >/dev/null 2>&1 || true
  rm -f "/etc/systemd/system/$u"
done
systemctl daemon-reload
rm -rf "$APP_DIR"
echo "已移除程式與服務。"

if [[ $PURGE -eq 1 ]]; then
  echo "即將『永久刪除』錄到的全部資料：$DATA_DIR 以及設定 $ETC_DIR"
  read -r -p "確定請輸入 DELETE： " ans
  if [[ "$ans" == "DELETE" && -n "$DATA_DIR" && "$DATA_DIR" != "/" ]]; then
    rm -rf "$DATA_DIR" "$ETC_DIR"
    userdel "$SVC_USER" >/dev/null 2>&1 || true
    echo "資料、設定與專用帳號已刪除。"
  else
    echo "未刪除資料。"
  fi
else
  echo "資料仍保留在 $DATA_DIR；設定仍保留在 $ETC_DIR。"
fi
