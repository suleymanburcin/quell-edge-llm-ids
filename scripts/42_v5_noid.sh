#!/usr/bin/env bash
# QUELL v5 — R4.1 control for the transformers: the v4 identifier-free feature set ("noid", 45 features) under the
# v5 protocol (same training rows, evaluation set and length rule), Edge-IIoTset only.
#   ModernBERT-base, seeds 42 1 2 3 4   (~1.5 GPU-h)   +   Qwen2.5-1.5B, seed 42   (~1.7 GPU-h)
# The classical detectors on this set are already produced by 31_v5_classic.py (classic_edge_iiotset_noid.json).
# By default the script waits until the 40_v5_queue2.sh line on the same GPU has finished, then runs.
# Usage (from the repo root):  nohup bash scripts/42_v5_noid.sh 0 > ~/quell_v5_logs/noid.log 2>&1 &
set -u
GPU=${1:-0}
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
busy () { ps -eo args | grep -v grep | grep -q "40_v5_queue2.sh $GPU"; }
if busy; then echo "=== $(date '+%F %T') waiting for queue2 line $GPU"; while busy; do sleep 300; done; fi
run () {   # model seed
  echo "=== $(date '+%F %T') GPU$GPU noid: $1 | seed $2"
  QUELL_GPU=$GPU QUELL_FEATSET=noid QUELL_MODEL=$1 QUELL_DATASETS=edge_iiotset QUELL_SEED=$2 \
    python scripts/32_v5_detect.py || echo "!!! FAILED: noid $1 $2"
}
for s in 42 1 2 3 4; do run answerdotai/ModernBERT-base $s; done
run Qwen/Qwen2.5-1.5B 42
echo "=== $(date '+%F %T') GPU$GPU noid control finished"
