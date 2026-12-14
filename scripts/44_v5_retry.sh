#!/usr/bin/env bash
# QUELL v5 — re-run the queue2 steps that failed on the YPB host because scripts/qlora_merge.py (and the GGUF helper
# scripts it bundles) were missing from that working copy: export:edge, rob:edge, rob:ciciot, rob:nbaiot,
# hsj:edge-qwen. Every step resumes and skips finished detectors. Runs alongside the queue2 lines (the CPU line has
# finished, so its two threads are free); the two jobs then share one GPU.
# Usage (from the repo root):  nohup bash scripts/44_v5_retry.sh 0 > ~/quell_v5_logs/retry.log 2>&1 &
set -u
GPU=${1:-0}
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false QUELL_GPU=$GPU
[ -x ~/llama.cpp/build/bin/llama-quantize ] && export QUELL_LLAMACPP=~/llama.cpp
python -c "import sys; sys.path.insert(0, 'scripts'); import qlora_merge" || { echo "qlora_merge still missing"; exit 1; }
step () { local name=$1; shift; echo "=== $(date '+%F %T') [retry] $name"; env "$@" || echo "!!! FAILED: $name"; }
step export:edge python scripts/39_v5_export.py --dataset edge_iiotset --seed 42
for D in edge_iiotset ciciot2023 nbaiot; do
  step rob:$D QUELL_DATASET=$D QUELL_SEED=42 python scripts/35_v5_robustness.py
done
step hsj:edge-qwen QUELL_DATASET=edge_iiotset QUELL_DETS=qwen15 QUELL_HSJ_N_LLM=100 QUELL_HSJ_MAX_ITER=20 \
     QUELL_HSJ_MAX_EVAL=300 QUELL_HSJ_INIT_SIZE=200 QUELL_HSJ_TIMEOUT=300 python scripts/36_v5_hsj.py
echo "=== $(date '+%F %T') [retry] finished"
