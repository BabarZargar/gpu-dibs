#!/bin/bash
# gpu_run.sh - wait until one of the GPUs is free enough, then run a command on it, inside a screen session.
#
# It starts a detached screen session straight away. Inside it, the script checks the GPUs every
# minute; as soon as one has enough free memory, it runs your command on that GPU (in your conda env)
# and saves everything it prints to a log file. The screen stays open afterwards so you can read it.
# If gpu-dibs is installed, it also reports waiting/started/finished/crashed (optional; see README).
#
# Usage:
#   bash gpu_run.sh -n NAME -g GB [-e ENV] [-u MAXUTIL] [-i SECONDS] [-l LOGFILE] -- command args...
#
#   -n  screen session name (required), e.g. bert_eval. Letters, digits, . _ - only.
#   -g  GB of free GPU memory the job needs (default 20)
#   -e  conda environment to activate (optional)
#   -u  only use a GPU whose utilisation is at most this % (default 100 = ignore utilisation)
#   -i  seconds between checks while waiting (default 60)
#   -l  log file (default $GPU_RUN_LOG_DIR/NAME.log, GPU_RUN_LOG_DIR defaults to ~/gpu_jobs)
#
# Example:
#   bash gpu_run.sh -n bert_eval -g 6 -e myenv -- python -u evaluate.py --out results.csv
#
# Then:  screen -r bert_eval       (watch it; detach again with Ctrl+A then D)
#        tail -f <logfile>         (or just follow the log)

NAME=""; NEED_GB=20; ENV=""; MAXUTIL=100; INTERVAL=60; LOG=""
while getopts "n:g:e:u:i:l:h" opt; do
  case $opt in
    n) NAME=$OPTARG;; g) NEED_GB=$OPTARG;; e) ENV=$OPTARG;; u) MAXUTIL=$OPTARG;;
    i) INTERVAL=$OPTARG;; l) LOG=$OPTARG;;
    h|*) sed -n '2,24p' "$0"; exit 1;;
  esac
done
shift $((OPTIND - 1))
[ "$1" = "--" ] && shift
if [ -z "$NAME" ] || [ $# -eq 0 ]; then echo "Need -n NAME and a command after --"; sed -n '2,24p' "$0"; exit 1; fi
LOG=${LOG:-${GPU_RUN_LOG_DIR:-$HOME/gpu_jobs}/$NAME.log}

# ---------- outer part: start the screen session and exit ----------
if [ -z "$_GPU_RUN_INNER" ]; then
  command -v screen >/dev/null || { echo "screen is not installed"; exit 1; }
  if screen -ls | grep -q "[.]$NAME[[:space:]]"; then echo "A screen called '$NAME' already exists. Pick another -n."; exit 1; fi
  mkdir -p "$(dirname "$LOG")"
  SELF=$(readlink -f "$0")
  CMD=$(printf '%q ' "$@")
  screen -dmS "$NAME" env _GPU_RUN_INNER=1 _GPU_RUN_DIR="$PWD" bash "$SELF" -n "$NAME" -g "$NEED_GB" \
         ${ENV:+-e "$ENV"} -u "$MAXUTIL" -i "$INTERVAL" -l "$LOG" -- bash -c "$CMD"
  echo "Started screen '$NAME'. It waits for a GPU with >= ${NEED_GB} GB free, then runs your command."
  echo "  watch:  screen -r $NAME   (detach: Ctrl+A then D)"
  echo "  log:    tail -f $LOG"
  exit 0
fi

# ---------- inner part: runs inside the screen ----------
cd "${_GPU_RUN_DIR:-$PWD}"
need_mb=$(( NEED_GB * 1024 ))

# gpu-dibs hooks (optional): if gpu-dibs isn't installed, dibs does nothing.
GPU_DIBS_BIN=${GPU_DIBS_BIN:-$(command -v gpu-dibs 2>/dev/null || echo "$HOME/.local/bin/gpu-dibs")}
dibs () { [ -x "$GPU_DIBS_BIN" ] && timeout 60 "$GPU_DIBS_BIN" job "$@" --name "$NAME" --pid $$ --log "$LOG" >/dev/null; return 0; }

pick_gpu () {   # prints the index of the GPU with the most free memory that meets the limits
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v need="$need_mb" -v maxu="$MAXUTIL" '$2 >= need && $3 <= maxu {print $2, $1}' \
    | sort -nr | head -1 | awk '{print $2}'
}

echo "[$(date '+%F %H:%M')] waiting for a GPU with >= ${NEED_GB} GB free (utilisation <= ${MAXUTIL}%)"
dibs waiting
while true; do
  GPU=$(pick_gpu)
  [ -n "$GPU" ] && break
  status=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
           | awk -F', *' '{printf "GPU%s %.1fGB free  ", $1, $2/1024}')
  echo "[$(date +%H:%M)] none free yet: $status- checking again in ${INTERVAL}s"
  sleep "$INTERVAL"
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID   # make CUDA's GPU numbering match nvidia-smi's
export CUDA_VISIBLE_DEVICES=$GPU
if [ -n "$ENV" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$ENV" || { echo "could not activate conda env $ENV"; dibs finished --gpu "$GPU" --exit-code 1; unset _GPU_RUN_INNER _GPU_RUN_DIR; exec bash; }
fi

echo "[$(date '+%F %H:%M')] GPU $GPU is free -> running (env ${ENV:-none}), log: $LOG" | tee -a "$LOG"
echo "command: $*" | tee -a "$LOG"
dibs started --gpu "$GPU"
"$@" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[$(date '+%F %H:%M')] finished with exit code $rc" | tee -a "$LOG"
dibs finished --gpu "$GPU" --exit-code "$rc"
echo "This screen stays open so you can read the output. Type 'exit' to close it."
unset _GPU_RUN_INNER _GPU_RUN_DIR   # so gpu_run.sh used from this shell starts a new screen again
exec bash
