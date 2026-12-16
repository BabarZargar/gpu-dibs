#!/bin/bash
# Fallback for servers where `loginctl enable-linger` isn't allowed (so no systemd user service).
#
# Keeps gpu-dibs running in a detached screen session called "gpu-dibs", restarting it 10 s after
# it exits. Safe to call repeatedly: if the session already exists, it does nothing. Use it from cron:
#
#   crontab -e
#   @reboot      bash $HOME/gpu-dibs/deploy/run-in-screen.sh
#   */5 * * * *  bash $HOME/gpu-dibs/deploy/run-in-screen.sh
#
# Watch it with:  screen -r gpu-dibs   (detach: Ctrl+A then D)
# Stop it with:   screen -S gpu-dibs -X quit

SESSION=gpu-dibs
BIN=${GPU_DIBS_BIN:-$HOME/.local/bin/gpu-dibs}

if [ "$1" = "--loop" ]; then
  while true; do
    "$BIN" run
    code=$?
    if [ "$code" -eq 2 ]; then
      echo "[$(date '+%F %H:%M')] config error (exit 2): fix config.toml, then: screen -S $SESSION -X quit"
      exec bash
    fi
    echo "[$(date '+%F %H:%M')] gpu-dibs exited with code $code; restarting in 10 s"
    sleep 10
  done
fi

command -v screen >/dev/null || { echo "screen is not installed"; exit 1; }
[ -x "$BIN" ] || { echo "gpu-dibs not found at $BIN (set GPU_DIBS_BIN)"; exit 1; }
if screen -ls | grep -q "[.]$SESSION[[:space:]]"; then
  exit 0
fi
screen -dmS "$SESSION" env GPU_DIBS_BIN="$BIN" bash "$(readlink -f "$0")" --loop
echo "started screen session '$SESSION'"
