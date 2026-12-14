#!/usr/bin/env bash
# QUELL v5 — restart after a host reset. Every step skips finished work (results JSON, per-fold files, HSJ progress
# files, training checkpoints), so nothing that has finished is computed again.
#   GPU0 : queue2 line 0 without the Edge export (done)  ->  42 noid control  ->  43 quantization (each waits for the previous)
#   GPU1 : queue2 line 1
# The CPU line of queue2 and the classical runs have finished and are not restarted.
# Logs are appended to ~/quell_v5_logs/{gpu0,gpu1,noid,quant}.log.
# Usage (from the repo root):  bash scripts/45_v5_restart.sh
set -u
cd "$(dirname "$0")/.."
LOGS=~/quell_v5_logs; mkdir -p "$LOGS"
if ps -eo args | grep -E "scripts/(3[1-9]|4[0-5])_v5" | grep -v grep | grep -vq "45_v5_restart"; then
  echo "A v5 process is already running — check with: bash scripts/41_v5_resume.sh status"; exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
[ -x ~/llama.cpp/build/bin/llama-quantize ] && export QUELL_LLAMACPP=~/llama.cpp
echo "=== $(date '+%F %T') restart after host reset" | tee -a "$LOGS/gpu0.log" "$LOGS/gpu1.log" >/dev/null

nohup env QUELL_SKIP=export:edge bash scripts/40_v5_queue2.sh 0 >> "$LOGS/gpu0.log" 2>&1 &
echo "GPU0 queue2 line 0 started (PID $!)"
sleep 2
nohup bash scripts/42_v5_noid.sh 0 >> "$LOGS/noid.log" 2>&1 &
echo "noid control started, waits for line 0 (PID $!)"
sleep 2
nohup env QUELL_WAIT_FOR=42_v5_noid.sh QUELL_GPU=0 python scripts/43_v5_quant.py >> "$LOGS/quant.log" 2>&1 &
echo "quantization started, waits for the noid control (PID $!)"
nohup bash scripts/40_v5_queue2.sh 1 >> "$LOGS/gpu1.log" 2>&1 &
echo "GPU1 queue2 line 1 started (PID $!)"
echo "Progress: bash scripts/41_v5_resume.sh status"
