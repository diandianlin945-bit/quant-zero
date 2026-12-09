#!/usr/bin/env bash
# One-time setup on the VPS. Touches only ~/twstk and the twstk block of the
# user's crontab. Never reads or writes /opt/quant9 or ~/twf.
set -euo pipefail

TWSTK_HOME="${TWSTK_HOME:-$HOME/twstk}"
REPO="https://github.com/diandianlin945-bit/quant-zero.git"
BRANCH="${TWSTK_BRANCH:-claude/twstk-f1-paper-trading-ks6u4y}"

if [ "$(TZ=Asia/Taipei date +%H%M)" -ge 0800 ] && [ "$(TZ=Asia/Taipei date +%H%M)" -lt 0830 ]; then
  echo "08:00-08:30 Taiwan time: not touching the VPS now. Run again after 08:30."; exit 1
fi

mkdir -p "$TWSTK_HOME"/{data,state,logs,models,private,paper,reports}
chmod 700 "$TWSTK_HOME/private"

if [ -d "$TWSTK_HOME/app/.git" ]; then
  git -C "$TWSTK_HOME/app" fetch origin "$BRANCH" && git -C "$TWSTK_HOME/app" checkout -q "$BRANCH" \
    && git -C "$TWSTK_HOME/app" pull -q --ff-only origin "$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO" "$TWSTK_HOME/app"
fi

if [ ! -x "$TWSTK_HOME/.venv/bin/python" ]; then
  python3 -m venv "$TWSTK_HOME/.venv"
fi
"$TWSTK_HOME/.venv/bin/pip" install -q --upgrade pip
"$TWSTK_HOME/.venv/bin/pip" install -q -r "$TWSTK_HOME/app/twstk/requirements.txt"
chmod +x "$TWSTK_HOME/app/twstk/deploy/run.sh"

# Telegram: reuse the existing bot. Put TOKEN=... and CHAT_ID=... in ~/twstk/tg.env (chmod 600).
if [ ! -f "$TWSTK_HOME/tg.env" ]; then
  for f in "$HOME/.tg.env" "$HOME/.telegram.env"; do
    if [ -f "$f" ]; then ln -s "$f" "$TWSTK_HOME/tg.env"; echo "telegram: linked $f"; break; fi
  done
fi
if [ ! -f "$TWSTK_HOME/tg.env" ]; then
  # read-only scan of /opt/quant9 and ~/twf; copies into ~/twstk/tg.env (chmod 600), never writes there
  python3 "$TWSTK_HOME/app/twstk/deploy/find_telegram.py" || echo "telegram: not set up yet (see message above)"
fi

cd "$TWSTK_HOME/app/twstk"
"$TWSTK_HOME/.venv/bin/python" -m twstk check
"$TWSTK_HOME/.venv/bin/python" -m pytest -q tests || { echo "tests failed: not installing cron"; exit 1; }

if [ "${1:-}" = "--cron" ]; then
  "$TWSTK_HOME/.venv/bin/python" deploy/install_cron.py
else
  echo "Dry run of the cron block (install with: $0 --cron):"
  "$TWSTK_HOME/.venv/bin/python" deploy/install_cron.py --dry-run | sed -n '/twstk (managed)/,$p'
fi
