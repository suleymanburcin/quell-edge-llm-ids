#!/usr/bin/env bash
# QUELL v5 — GPU queues for step 32 (two GPUs, run in parallel). Finished runs are skipped on restart.
# Usage (from the repo root):
#   nohup bash scripts/33_v5_queue.sh 0 > ~/v5_gpu0.log 2>&1 &
#   nohup bash scripts/33_v5_queue.sh 1 > ~/v5_gpu1.log 2>&1 &
# Progress: grep -h "macroF1=" ~/v5_gpu*.log ; ls results/v5/detect_*.json
set -u
GPU=$1
cd "$(dirname "$0")/.."
run () {   # model dataset(s) seed
  echo "=== $(date '+%F %T') GPU$GPU: $1 | $2 | seed $3"
  QUELL_GPU=$GPU QUELL_MODEL=$1 QUELL_DATASETS=$2 QUELL_SEED=$3 python scripts/32_v5_detect.py || echo "!!! FAILED: $1 $2 $3"
}
Q15=Qwen/Qwen2.5-1.5B; Q05=Qwen/Qwen2.5-0.5B; LL=unsloth/Llama-3.2-1B; MB=answerdotai/ModernBERT-base

if [ "$GPU" = "0" ]; then
  # Priority 1: main Edge-IIoTset row, 5 seeds (R4.1, R4.4)            ~ 5 x 2.3 h
  for s in 42 1 2 3 4; do run $Q15 edge_iiotset $s; done
  # Priority 2: N-BaIoT with the new split (R3.3)                        ~ 3 x 7.7 h
  for s in 42 1 2; do run $Q15 nbaiot $s; done
  # Priority 4 (if time): seeds 3, 4 on N-BaIoT
  for s in 3 4; do run $Q15 nbaiot $s; done
else
  # Priority 1: encoder baseline (R3.4) and 0.5B (R4.2) on Edge-IIoTset, 5 seeds
  for s in 42 1 2 3 4; do run $MB edge_iiotset $s; done
  for s in 42 1 2 3 4; do run $Q05 edge_iiotset $s; done
  # Priority 2: CICIoT2023 on the fixed evaluation subset (R3.3)        ~ 3 x 3.4 h
  for s in 42 1 2; do run $Q15 ciciot2023 $s; done
  for s in 42 1 2 3 4; do run $MB ciciot2023,nbaiot $s; done
  # Priority 3: second LLM family and 0.5B on the other datasets (single seed, marked as such)
  for s in 42 1 2; do run $LL edge_iiotset $s; done
  run $Q05 ciciot2023,nbaiot 42
  # Priority 4 (if time)
  for s in 3 4; do run $Q15 ciciot2023 $s; done
fi
echo "=== $(date '+%F %T') GPU$GPU queue finished"
