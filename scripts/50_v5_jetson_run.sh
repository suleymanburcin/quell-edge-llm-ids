#!/usr/bin/env bash
# QUELL v5 — all on-device measurements on the Jetson Orin Nano Super, in one resumable run.
#   0. device state (power mode, clocks, desktop, memory, versions) -> results/state.txt ; continuous tegrastats log
#   1. idle board power (60 s, nothing loaded) -> results/idle_power.json   (energies are reported gross and net of it)
#   2. RF / XGBoost / MLP (Python + ONNX Runtime) and ModernBERT (ONNX Runtime, CPU and GPU if available), 3 datasets
#   3. Qwen2.5-1.5B and -0.5B as GGUF F16 / Q8_0 / Q4_K_M (llama.cpp, all layers on GPU, trained head):
#        accuracy + agreement with the FP16 merged model on 1,000 Edge-IIoTset device records, batch-1 cost;
#        concurrent requests (2, 4) on 300 records; cost at CICIoT2023 lengths (300 records)
#   4. cost at N-BaIoT lengths (causal prefill in 512-token chunks, as in the first submission)  — last, longest inputs
#   5. optional (QUELL_TRY_NBAIOT_SINGLE=1): single-pass N-BaIoT attempt with the 1.5B Q4_K_M, for the reboot diagnosis
# Before: sudo bash scripts/50_v5_jetson_prep.sh   (MAXN_SUPER, jetson_clocks, desktop stopped)
# Usage:  cd ~/jetson_bundle_v5 && nohup bash scripts/50_v5_jetson_run.sh > results/run.log 2>&1 &     (tail -f results/run.log)
# Every step is skipped when its output file exists, so the script can simply be started again after an interruption.
set -uo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"; S="$B/scripts"; R="$B/results"; mkdir -p "$R"
LCPP="${LCPP:-$HOME/llama.cpp-quell}"; SRVBIN="$LCPP/build/bin/llama-server"; PORT=8088
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
log() { echo "[$(date '+%F %T')] $*"; }
E="$B/edge_iiotset_s42"; CI="$B/ciciot2023_s42/qwen15/subset.jsonl"; NB="$B/nbaiot_s42/qwen15/subset.jsonl"

# ---- 0. state ---------------------------------------------------------------------------------------------------------
{
  echo "date: $(date -Is)"; echo "uptime: $(uptime)"; cat /etc/nv_tegra_release | head -1; uname -a
  echo "--- nvpmodel"; nvpmodel -q 2>&1
  echo "--- jetson_clocks (recorded by the prep script as root)"; cat "$R/clocks.txt" 2>/dev/null || echo "missing: run the prep script"
  echo "--- desktop"; systemctl is-active gdm3 2>&1; systemctl get-default
  echo "--- memory"; free -m
  echo "--- llama.cpp"; git -C "$LCPP" rev-parse HEAD 2>&1; ls -l "$SRVBIN" 2>&1
  echo "--- python"; python3 -c "import numpy,sklearn,xgboost,onnxruntime as o;print('numpy',numpy.__version__,'sklearn',sklearn.__version__,'xgboost',xgboost.__version__,'onnxruntime',o.__version__,o.get_available_providers())" 2>&1 | grep -v -i warn
} > "$R/state_$(date +%H%M%S).txt"
nvpmodel -q 2>/dev/null | grep -q MAXN || log "WARNING: power mode is not MAXN_SUPER (run the prep script)"
systemctl is-active --quiet gdm3 && log "WARNING: desktop (gdm3) is running (run the prep script)"
[ -x "$SRVBIN" ] || { log "llama-server not found at $SRVBIN"; exit 1; }
log "llama.cpp $(git -C "$LCPP" rev-parse --short HEAD) ; export commit $(cat "$E/qwen15/llama_cpp_commit.txt")"

# continuous log (1 s) for the whole run: power, RAM, swap, temperatures — survives a reboot (line-buffered to disk)
stdbuf -oL tegrastats --interval 1000 | while read -r l; do echo "$(date '+%F %T') $l"; done >> "$R/tegra_watch.log" &
WATCH=$!
trap 'kill $WATCH 2>/dev/null; pkill -P $$ tegrastats 2>/dev/null' EXIT

# ---- 1. idle ------------------------------------------------------------------------------------------------------------
if [ ! -f "$R/idle_power.json" ]; then log "settle 30 s, then idle power 60 s"; sleep 30; python3 "$S/v5_jetson_power.py" --idle 60 "$R"; fi

# ---- 2. small detectors -----------------------------------------------------------------------------------------------
for ds in edge_iiotset ciciot2023 nbaiot; do
  [ -f "$R/small_$ds.json" ] && grep -q '"onnx_file_mb"' "$R/small_$ds.json" && continue
  log "=== small detectors: $ds ==="; python3 "$S/50_v5_jetson_small.py" --bundle "$B" --datasets "$ds" || log "small $ds failed"
done
ORTGPU="${ORTGPU:-$HOME/ortgpu}"      # onnxruntime-gpu installed apart (pip --target), used only for the ModernBERT GPU pass
if [ -d "$ORTGPU/onnxruntime" ]; then
  for ds in edge_iiotset ciciot2023 nbaiot; do
    [ -f "$R/small_${ds}_gpu.json" ] && grep -q '"onnx_file_mb"' "$R/small_${ds}_gpu.json" && continue
    log "=== ModernBERT on GPU (onnxruntime-gpu): $ds ==="
    PYTHONPATH="$ORTGPU" python3 "$S/50_v5_jetson_small.py" --bundle "$B" --datasets "$ds" --only-modernbert --tag _gpu || log "ModernBERT GPU $ds failed"
  done
fi

# ---- llama-server helpers ---------------------------------------------------------------------------------------------
maxlen() { python3 -c "import json,sys; print(max(len(json.loads(l)['ids']) for l in open(sys.argv[1])))" "$1"; }
up() { awk -v n="$1" 'BEGIN{u=int((n+16+63)/64)*64; if(u<512)u=512; print u}'; }
SRV=""
start_srv() {  # $1 model  $2 ubatch  $3 slots  $4 mode(embed|complete)  $5 log
  local extra="--embeddings --pooling last" ctx=$(( $2 * $3 ))
  # completion path: llama-server keeps every processed prompt state in a host-RAM prompt cache (--cache-ram, default
  # 8192 MiB, larger than the 7.4 GiB board); at N-BaIoT lengths (~41 MB per 1,440-token prompt) it filled RAM and swap
  # and reset the board (13 Dec, results/tegra_watch.log). Disabled here; the embedding path did not grow.
  [ "$4" = complete ] && { extra="--cache-ram 0"; ctx=2048; }
  "$SRVBIN" -m "$1" $extra -c "$ctx" -b "$ctx" -ub "$2" -np "$3" -ngl 99 --port $PORT > "$5" 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return 0
    kill -0 $SRV 2>/dev/null || return 1; sleep 2
  done; return 1
}
stop_srv() { [ -n "$SRV" ] && { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; }; SRV=""; sleep 5; sync; }
fail_note() {  # $1 out-json $2 server-log $3 reason
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
log = open(sys.argv[2], errors="replace").read().splitlines()[-40:]
json.dump(dict(status="failed", reason=sys.argv[3], server_log_tail=log), open(sys.argv[1], "w"), indent=1)
PY
}
llm() {  # $1 model-dir  $2 tag  $3 out-json  $4 ubatch  $5 slots  $6 mode  then extra args for 50_v5_jetson_llm.py
  local md="$1" T="$2" out="$3" ub="$4" np="$5" mode="$6"; shift 6
  [ -f "$out" ] && { log "skip (exists): $(basename "$out")"; return; }
  local slog="$R/server_$(basename "$out" .json).log"
  log "--- $(basename "$out")  (ubatch $ub, slots $np, $mode)"
  if start_srv "$md/model-$T.gguf" "$ub" "$np" "$mode" "$slog"; then
    # memory guard: stop the server if available memory falls below 300 MB (recorded as a failure, no board reset)
    ( while kill -0 $SRV 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
        if [ "$a" -lt 300 ]; then echo "[guard] MemAvailable ${a} MB -> server stopped" >> "$slog"; kill $SRV; fi; sleep 1; done ) &
    python3 "$S/50_v5_jetson_llm.py" --model-dir "$md" --tag "$T" --out "$R" --server-pid "$SRV" --ubatch "$ub" --name "$(basename "$out")" "$@" \
      || fail_note "$out" "$slog" "evaluation error"
  else
    log "server did not start (see $(basename "$slog"))"; fail_note "$out" "$slog" "llama-server did not start"
  fi
  stop_srv
}

# ---- 3. decoder detectors -----------------------------------------------------------------------------------------------
ML_E=$(maxlen "$E/qwen15/subset.jsonl"); UB_E=$(up "$ML_E"); UB_C=$(up "$(maxlen "$CI")")
for M in qwen15 qwen05; do
  MD="$E/$M"
  for T in q4_k_m q8_0 f16; do
    [ -f "$MD/model-$T.gguf" ] || { log "missing $MD/model-$T.gguf"; continue; }
    llm "$MD" "$T" "$R/llm_edge_iiotset_${M}_${T}_c1.json" "$UB_E" 1 embed --limit 1000
    for K in 2 4; do
      # ubatch holds K whole sequences so the server can batch them (embeddings need each sequence inside one ubatch)
      llm "$MD" "$T" "$R/llm_edge_iiotset_${M}_${T}_c${K}.json" "$(up $((K * ML_E)))" "$K" embed --limit 300 --concurrency "$K"
    done
    if [ "$UB_C" -le 1024 ]; then
      llm "$MD" "$T" "$R/llm_edge_iiotset_${M}_${T}_len-ciciot2023_c1.json" "$UB_C" 1 embed --limit 300 --ids-from "$CI"
    fi
  done
done

# ---- 4. N-BaIoT lengths: causal prefill in 512-token chunks (cost only) ----------------------------------------------------
for M in qwen15 qwen05; do
  for T in q4_k_m q8_0 f16; do
    [ -f "$E/$M/model-$T.gguf" ] || continue
    llm "$E/$M" "$T" "$R/llm_edge_iiotset_${M}_${T}_len-nbaiot_c1.json" 512 1 complete --limit 300 --ids-from "$NB" --endpoint completion
  done
done

# ---- 5. optional single-pass N-BaIoT attempt (reboot diagnosis; everything above is already on disk) ------------------
if [ "${QUELL_TRY_NBAIOT_SINGLE:-0}" = 1 ]; then
  UB_N=$(up "$(maxlen "$NB")"); sync
  log "single-pass N-BaIoT attempt, 1.5B Q4_K_M, ubatch $UB_N (if the board resets, results/tegra_watch.log keeps the last seconds)"
  llm "$E/qwen15" q4_k_m "$R/llm_edge_iiotset_qwen15_q4_k_m_len-nbaiot_single_c1.json" "$UB_N" 1 embed --limit 100 --ids-from "$NB"
fi

ls -l "$E"/qwen*/model-*.gguf > "$R/gguf_sizes.txt"
tar -czf "$HOME/quell_v5_jetson_results.tgz" -C "$B" results
log "DONE -> $HOME/quell_v5_jetson_results.tgz  (send this file)"
