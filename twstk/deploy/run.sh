#!/usr/bin/env bash
# Wrapper used by cron: python -m twstk <command> with the twstk venv.
set -u
TWSTK_HOME="${TWSTK_HOME:-$HOME/twstk}"
export TWSTK_HOME
APP="$TWSTK_HOME/app/twstk"
mkdir -p "$TWSTK_HOME/logs"
cd "$APP" || exit 1
exec "$TWSTK_HOME/.venv/bin/python" -m twstk "$@" >> "$TWSTK_HOME/logs/cron.log" 2>&1
