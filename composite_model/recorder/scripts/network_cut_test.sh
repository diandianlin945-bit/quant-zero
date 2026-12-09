#!/usr/bin/env bash
# 驗收項目 2：故意切斷「錄製程式自己」的網路 5 分鐘，證明會自動恢復、缺口有正確記錄。
#
#   sudo bash scripts/network_cut_test.sh            # 斷 300 秒
#   sudo bash scripts/network_cut_test.sh 120        # 斷 120 秒
#
# 安全性：只擋「qzrecorder 這個專用帳號」送出的封包（iptables owner 規則），
# VPS 上其他服務的網路完全不受影響。腳本結束（含中途 Ctrl-C）一定會把規則移除。
set -euo pipefail

SECONDS_CUT="${1:-300}"
SVC_USER=qzrecorder
APP_DIR=/opt/composite-recorder
CONFIG=/etc/composite-recorder/config.yaml

[[ $EUID -eq 0 ]] || { echo "請用 sudo 執行。" >&2; exit 1; }
command -v iptables >/dev/null || { echo "找不到 iptables，無法進行此測試。" >&2; exit 1; }
SVC_UID="$(id -u "$SVC_USER")"
systemctl is-active --quiet composite-recorder.service || { echo "錄製程式沒有在執行，請先啟動。" >&2; exit 1; }

RULE4=(OUTPUT -m owner --uid-owner "$SVC_UID" -j REJECT)
HAVE6=0; command -v ip6tables >/dev/null && HAVE6=1
cleanup() {
  iptables -D "${RULE4[@]}" 2>/dev/null || true
  [[ $HAVE6 -eq 1 ]] && ip6tables -D "${RULE4[@]}" 2>/dev/null || true
}
trap cleanup EXIT

CUT_START_MS=$(( $(date +%s%N) / 1000000 ))
iptables -I "${RULE4[@]}"
[[ $HAVE6 -eq 1 ]] && ip6tables -I "${RULE4[@]}" 2>/dev/null || true
echo "已切斷錄製程式的網路，開始時間 (UTC ms)：$CUT_START_MS；等待 ${SECONDS_CUT} 秒…"
sleep "$SECONDS_CUT"
cleanup
CUT_END_MS=$(( $(date +%s%N) / 1000000 ))
echo "網路已恢復，結束時間 (UTC ms)：$CUT_END_MS；再等 150 秒讓程式自動重連…"
sleep 150

sudo -u "$SVC_USER" "$APP_DIR/venv/bin/python" "$APP_DIR/scripts/acceptance_report.py" \
  --config "$CONFIG" --cut-start-ms "$CUT_START_MS" --cut-end-ms "$CUT_END_MS"
