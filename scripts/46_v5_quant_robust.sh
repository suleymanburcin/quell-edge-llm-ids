#!/usr/bin/env bash
# QUELL v5 — RQ4, effect of quantization on robustness: the Edge-IIoTset noise sweep and the Eq. (7) evasion of
# 35_v5_robustness.py for the seed-42 Qwen2.5-1.5B detector in the workstation formats of Table IV (FP16 merged into the
# de-quantized NF4 base; LLM.int8() of that model). The trained NF4 form is already in robustness_edge_iiotset_s42.json.
# Waits until 43_v5_quant.py has finished (same GPU), then runs. Resumable.
# Usage (from the repo root):  nohup bash scripts/46_v5_quant_robust.sh 0 > ~/quell_v5_logs/quant_robust.log 2>&1 &
set -u
GPU=${1:-0}
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
busy () { ps -eo args | grep -q "[4]3_v5_quant.py\|[4]2_v5_noid.sh"; }
if busy; then echo "=== $(date '+%F %T') waiting for 42_v5_noid.sh / 43_v5_quant.py"; while busy; do sleep 300; done; fi
echo "=== $(date '+%F %T') GPU$GPU robustness of Qwen2.5-1.5B at FP16 and INT8 (Edge-IIoTset, seed 42)"
QUELL_GPU=$GPU QUELL_DATASET=edge_iiotset QUELL_SEED=42 QUELL_DETS=qwen15@fp16,qwen15@int8 \
  python scripts/35_v5_robustness.py || echo "!!! FAILED: quant robustness"
echo "=== $(date '+%F %T') finished"
