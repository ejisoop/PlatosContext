#!/usr/bin/env bash
# usage: ./gpu_run.sh NAME MEMMAX cmd...   Waits (<= MAX_WAIT) for a GPU no other user is on,
# re-checks eric's 2-GPU cap and eric-headroom right before launch, runs once (no retry).
set -u; cd "$(dirname "$0")"; source ./gpu_lib.sh; mkdir -p logs
name=$1; mem=$2; shift 2; MAX_WAIT=${MAX_WAIT:-28800}; start=$(date +%s)
while :; do
  gpu=$(pick_gpu)
  [ -n "$gpu" ] && ~/.local/bin/eric-headroom >/dev/null && break
  [ $(( $(date +%s) - start )) -gt "$MAX_WAIT" ] && { echo "[$(date '+%F %T')] $name: gave up waiting" >> logs/queue.log; exit 1; }
  sleep 60
done
echo "[$(date '+%F %T')] launch $name on GPU $gpu" >> logs/queue.log
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  systemd-run --user --scope -q -p MemoryMax="$mem" -p TasksMax=256 "$@" > "logs/$name.log" 2>&1
rc=$?; echo "[$(date '+%F %T')] $name exit=$rc" >> logs/queue.log; exit $rc
