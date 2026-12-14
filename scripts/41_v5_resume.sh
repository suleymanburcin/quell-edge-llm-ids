#!/usr/bin/env bash
# QUELL v5 — resume everything that is still missing after the main run (steps 31-40), in three background lines.
#   GPU1 : Qwen2.5-0.5B Edge-IIoTset seed 42 (32)  ->  Jetson bundle for Edge seed 42 (39)  ->  queue2 line 1 (40)
#   GPU0 : queue2 line 0 (40) without the Edge export (done on GPU1 once the 0.5B model exists)
#   CPU  : classical detectors still missing (31: N-BaIoT rf/xgb/mlp, CICIoT2023 mlp s1-4)  ->  queue2 cpu line (40)
# Finished work is skipped everywhere, so the script can be started again after an interruption.
# The container has a 4-core CPU quota: one thread per GPU line, two for the CPU line.
#
# Usage (from the repo root):
#   bash scripts/41_v5_resume.sh            start the three lines (returns immediately)
#   bash scripts/41_v5_resume.sh status     progress summary
set -u
cd "$(dirname "$0")/.."
LOGS=~/quell_v5_logs; mkdir -p "$LOGS"

if [ "${1:-}" = "status" ]; then
  echo "--- running"; ps -eo pid,etime,args | grep -E "scripts/(3[1-9]|4[023])_v5" | grep -v grep || echo "(none)"
  echo "--- steps";   grep -h "^=== \|!!! FAILED" "$LOGS"/*.log 2>/dev/null | tail -n 25
  echo "--- results"; ls results/v5/*.json 2>/dev/null | wc -l; ls results/v5/ 2>/dev/null | grep -vE "^detect_|^classic_" | head -n 40
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
  exit 0
fi

if ps -eo args | grep -E "scripts/(3[1-9]|4[023])_v5" | grep -vq grep; then
  echo "A v5 process is already running — check with: bash scripts/41_v5_resume.sh status"; exit 1
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
[ -x ~/llama.cpp/build/bin/llama-quantize ] && export QUELL_LLAMACPP=~/llama.cpp \
  || echo "note: ~/llama.cpp/build/bin/llama-quantize not found — GGUF files will be skipped in the export step"

nohup bash -c '
  echo "=== $(date "+%F %T") GPU1: Qwen/Qwen2.5-0.5B | edge_iiotset | seed 42"
  QUELL_GPU=1 QUELL_MODEL=Qwen/Qwen2.5-0.5B QUELL_DATASETS=edge_iiotset QUELL_SEED=42 python scripts/32_v5_detect.py \
    || echo "!!! FAILED: Qwen0.5B edge 42"
  echo "=== $(date "+%F %T") GPU1: export edge_iiotset seed 42"
  QUELL_GPU=1 python scripts/39_v5_export.py --dataset edge_iiotset --seed 42 || echo "!!! FAILED: export:edge"
  bash scripts/40_v5_queue2.sh 1
' > "$LOGS/gpu1.log" 2>&1 &
echo "GPU1 line started (PID $!)"

nohup env QUELL_SKIP=export:edge bash scripts/40_v5_queue2.sh 0 > "$LOGS/gpu0.log" 2>&1 &
echo "GPU0 line started (PID $!)"

nohup bash -c '
  echo "=== $(date "+%F %T") CPU: classical detectors (missing runs only)"
  OMP_NUM_THREADS=2 QUELL_NJOBS=2 python scripts/31_v5_classic.py || echo "!!! FAILED: classic"
  bash scripts/40_v5_queue2.sh cpu
' > "$LOGS/cpu.log" 2>&1 &
echo "CPU line started (PID $!)"
echo "Logs: $LOGS/{gpu0,gpu1,cpu}.log    Progress: bash scripts/41_v5_resume.sh status"
