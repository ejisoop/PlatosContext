#!/usr/bin/env bash
# Wait for a GPU with NO other users' processes, then run each extraction on it.
# Re-checks GPU exclusivity, eric's global 2-GPU cap and eric-headroom right
# before EVERY launch. Gives up after MAX_WAIT seconds. No auto-respawn on failure.
set -u
cd "$(dirname "$0")"
MAX_WAIT=${MAX_WAIT:-28800}   # 8h
POLL=60
MODELS=(
  "Qwen/Qwen2.5-1.5B qwen25_1p5b"
  "Qwen/Qwen3-1.7B-Base qwen3_1p7b"
  "ibm-granite/granite-4.0-h-1b-base granite4h_1b 2"
  "tiiuae/Falcon-H1-1.5B-Base falconh1_1p5b 2"
  "LiquidAI/LFM2-1.2B lfm2_1p2b"
)
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue.log; }
mkdir -p logs

source ./gpu_lib.sh

start=$(date +%s)
for entry in "${MODELS[@]}"; do
  read -r model name bs <<<"$entry"; bs=${bs:-32}
  [ -f "reps/$name.npy" ] && { log "skip $name (done)"; continue; }
  while :; do
    gpu=$(pick_gpu)
    if [ -n "$gpu" ] && ~/.local/bin/eric-headroom >/dev/null; then break; fi
    if [ $(( $(date +%s) - start )) -gt "$MAX_WAIT" ]; then log "gave up waiting for a free GPU"; exit 1; fi
    sleep "$POLL"
  done
  log "launch $name on GPU $gpu (bs=$bs)"
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    systemd-run --user --scope -q -p MemoryMax=16G -p TasksMax=256 \
    .venv/bin/python extract.py "$model" "$name" --bs "$bs" > "logs/$name.log" 2>&1
  rc=$?
  log "$name exit=$rc"
  [ $rc -ne 0 ] && log "  (failed; not retrying — see logs/$name.log)"
done
log "queue finished"
