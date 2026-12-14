#!/usr/bin/env bash
# QUELL v5 part 2 — queues for steps 34-39 (two GPU lines + one CPU line). Every step is resumable and skips finished
# work; a step whose saved model (from 31/32) does not exist yet is skipped with a message — re-run the queue later.
# CPU quota of the container is 4 cores (nproc shows 48): each line runs single-threaded (OMP_NUM_THREADS=1), the CPU
# line uses 2 threads; together with the two 33_v5_queue.sh training lines this stays within 4 cores.
#
# Usage (from the repo root):
#   nohup bash scripts/40_v5_queue2.sh 0   > ~/v5p2_gpu0.log 2>&1 &
#   nohup bash scripts/40_v5_queue2.sh 1   > ~/v5p2_gpu1.log 2>&1 &
#   nohup bash scripts/40_v5_queue2.sh cpu > ~/v5p2_cpu.log  2>&1 &
# Optional: wait for a running process (e.g. the 33_v5_queue.sh line on the same GPU) before starting:
#   nohup bash scripts/40_v5_queue2.sh 0 --after <PID> > ~/v5p2_gpu0.log 2>&1 &
# Optional env: QUELL_LLAMACPP=~/llama.cpp (GGUF conversion in the export step), QUELL_SKIP="gen,hsj" (skip steps)
# Progress:   grep -h "DONE\|FAILED\|skip" ~/v5p2_*.log ;  python scripts/34_v5_generalization.py --status
set -u
LINE=$1; shift || true
AFTER=""; [ "${1:-}" = "--after" ] && AFTER=${2:-}
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
SKIP=",${QUELL_SKIP:-},"
if [ -n "$AFTER" ]; then
  echo "=== $(date '+%F %T') waiting for PID $AFTER"; while kill -0 "$AFTER" 2>/dev/null; do sleep 300; done
fi
step () {  # step name, then VAR=value assignments, then the command (run through env)
  local name=$1; shift
  case "$SKIP" in *",$name,"*|*",${name%%:*},"*) echo "=== skip $name (QUELL_SKIP)"; return;; esac
  echo "=== $(date '+%F %T') [$LINE] $name"
  env "$@" || echo "!!! FAILED: $name"
}
P=python
if [ "$LINE" = "0" ]; then
  G="QUELL_GPU=0"
  # 1. Jetson bundle for Edge-IIoTset seed 42 (Qwen 1.5B + 0.5B merge/GGUF, ModernBERT + RF/XGB/MLP ONNX)   ~0.5-1 h
  step export:edge $G $P scripts/39_v5_export.py --dataset edge_iiotset --seed 42
  # 2. robustness Edge (noise a/b + Eq. 7 evasion), all five detectors                                        ~1 h
  step rob:edge $G QUELL_DATASET=edge_iiotset QUELL_SEED=42 $P scripts/35_v5_robustness.py
  # 3. HSJ Edge, Qwen 1.5B (reduced query budget for the LLM, 100 records; see notes)                          ~3-6 h
  step hsj:edge-qwen $G QUELL_DATASET=edge_iiotset QUELL_DETS=qwen15 QUELL_HSJ_N_LLM=100 QUELL_HSJ_MAX_ITER=20 \
       QUELL_HSJ_MAX_EVAL=300 QUELL_HSJ_INIT_SIZE=200 QUELL_HSJ_TIMEOUT=300 $P scripts/36_v5_hsj.py
  # 4. generalization Edge, Qwen 1.5B, folds 0-6 (GPU1 takes 7-13)                                            ~10 h
  step gen:edge-qwen-a $G QUELL_DATASET=edge_iiotset QUELL_DETS=qwen15 QUELL_FOLDS=0-6 $P scripts/34_v5_generalization.py
  # 5. other datasets
  step rob:ciciot $G QUELL_DATASET=ciciot2023 QUELL_SEED=42 $P scripts/35_v5_robustness.py
  step rob:nbaiot $G QUELL_DATASET=nbaiot QUELL_SEED=42 $P scripts/35_v5_robustness.py
  # (CICIoT2023 generalization with Qwen 1.5B is NOT queued: ~21 GPU-h; v4 reported LLM generalization on Edge-IIoTset and
  #  N-BaIoT only. CICIoT2023 generalization is run for ModernBERT and the classical detectors.)
  step gen:nbaiot-qwen $G QUELL_DATASET=nbaiot QUELL_DETS=qwen15 QUELL_FOLDS=0 $P scripts/34_v5_generalization.py
  step export:ciciot $G $P scripts/39_v5_export.py --dataset ciciot2023 --seed 42 --llms qwen15 --skip-gguf
  step export:nbaiot $G $P scripts/39_v5_export.py --dataset nbaiot --seed 42 --llms qwen15 --skip-gguf
elif [ "$LINE" = "1" ]; then
  G="QUELL_GPU=1"
  # 1. HSJ Edge, ModernBERT at the setting used for Qwen (100 records, 20 it / 300 eval)                     ~1 h
  step hsj:edge-mb-matched $G QUELL_DATASET=edge_iiotset QUELL_DETS=modernbert QUELL_HSJ_N_LLM=100 QUELL_HSJ_MAX_ITER=20 \
       QUELL_HSJ_MAX_EVAL=300 QUELL_HSJ_INIT_SIZE=200 QUELL_HSJ_TIMEOUT=300 $P scripts/36_v5_hsj.py
  # 2. generalization Edge: ModernBERT all folds, then Qwen 1.5B folds 7-13                                   ~3.5 h + ~10 h
  step gen:edge-mb $G QUELL_DATASET=edge_iiotset QUELL_DETS=modernbert $P scripts/34_v5_generalization.py
  step gen:edge-qwen-b $G QUELL_DATASET=edge_iiotset QUELL_DETS=qwen15 QUELL_FOLDS=7-13 $P scripts/34_v5_generalization.py
  # 3. other datasets
  step gen:ciciot-mb $G QUELL_DATASET=ciciot2023 QUELL_DETS=modernbert $P scripts/34_v5_generalization.py
  step gen:nbaiot-mb $G QUELL_DATASET=nbaiot QUELL_DETS=modernbert $P scripts/34_v5_generalization.py
  step gen:nbaiot-qwen-b $G QUELL_DATASET=nbaiot QUELL_DETS=qwen15 QUELL_FOLDS=1 $P scripts/34_v5_generalization.py
  step hsj:ciciot-mb $G QUELL_DATASET=ciciot2023 QUELL_DETS=modernbert QUELL_HSJ_N_LLM=100 QUELL_HSJ_MAX_ITER=20 \
       QUELL_HSJ_MAX_EVAL=300 QUELL_HSJ_INIT_SIZE=200 QUELL_HSJ_TIMEOUT=300 $P scripts/36_v5_hsj.py
  # 4. (if time) ModernBERT HSJ at the full budget of the classical runs (300 records, 50 it / 1000 eval)     ~8 h
  step hsj:edge-mb-full $G QUELL_DATASET=edge_iiotset QUELL_DETS=modernbert $P scripts/36_v5_hsj.py
elif [ "$LINE" = "cpu" ]; then
  C="OMP_NUM_THREADS=2"
  # cascade + calibration from the saved prediction files (re-run whenever new preds land)                  minutes
  step cascade $C $P scripts/37_v5_cascade.py
  # HSJ for the classical detectors: full budget (300 records, 50 it / 1000 eval) and the matched LLM setting
  for D in edge_iiotset ciciot2023 nbaiot; do
    step hsj:$D-classic $C QUELL_DATASET=$D QUELL_DETS=rf,xgb $P scripts/36_v5_hsj.py
    step hsj:$D-classic-matched $C QUELL_DATASET=$D QUELL_DETS=rf,xgb QUELL_HSJ_N=100 QUELL_HSJ_MAX_ITER=20 \
         QUELL_HSJ_MAX_EVAL=300 QUELL_HSJ_INIT_SIZE=200 QUELL_HSJ_TIMEOUT=300 $P scripts/36_v5_hsj.py
  done
  # generalization, classical detectors (CPU)
  for D in edge_iiotset ciciot2023 nbaiot; do
    step gen:$D-classic $C QUELL_DATASET=$D QUELL_DETS=rf,xgb,mlp $P scripts/34_v5_generalization.py
  done
  # R3.2 token statistics (tokenizer only)
  step compact $C $P scripts/38_v5_compact.py
  step cascade-final $C $P scripts/37_v5_cascade.py
else
  echo "usage: $0 0|1|cpu [--after PID]"; exit 1
fi
echo "=== $(date '+%F %T') [$LINE] queue2 finished"
