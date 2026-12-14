# Provenance of the v5 results

For every file in `results/v5/`: the script that produced it, its settings, the raw log of the run (`logs/v5/`) and
where the result is used in the manuscript (second revision, IoT-76697-2026). All runs were on the GPU host
(2× RTX A5500, container with a 4-core CPU quota) unless noted. Times printed in the logs are the host clock (UTC).
± values are **sample** standard deviations (ddof = 1) over seeds.

## Common protocol (`scripts/quell_v5.py`, `results/v5/protocol_v5.json`)

| item | setting |
|---|---|
| seeds | 42, 1, 2, 3, 4 (`set_all_seeds` for Python, NumPy and PyTorch) |
| training rows | class-capped subset of the training partition, at most 2,000 records per class, drawn per seed (`train_s<seed>`) |
| evaluation rows | one fixed set for every detector: the full Edge-IIoTset test partition (31,567 records); a class-stratified subset of 60,000 records of the CICIoT2023 and N-BaIoT test partitions (N-BaIoT 59,999), seed 0 |
| device subset | 3,000-record class-stratified subset of the evaluation rows (Edge-IIoTset 3,002, CICIoT2023 3,173, N-BaIoT 3,003), used for the robustness runs, the export parity checks and the Jetson |
| Edge-IIoTset features | strict set, 41 features: the v4 identifier-free set (45) without `tcp.ack_raw`, `tcp.seq`, `tcp.ack`, `tcp.checksum` (`STRICT_DROP`); `noid` = the v4 set, used only as a control |
| N-BaIoT split | per class, capture files grouped and assigned to train/val/test (`30_v5_prepare.py`); every class is present in test; file lists in `nbaiot_split_v5_files.json` |
| max length | one rule for every transformer: 99th percentile of the token length of 3,000 training records (seed 0) + 16, capped at 2048 |
| transformers | Qwen2.5-1.5B / 0.5B, Llama-3.2-1B: QLoRA on the NF4 base (r 16, α 32, dropout 0.05, `q_proj`,`v_proj`, `modules_to_save=score`), lr 2e-4, batch 2 × 8, 2 epochs; ModernBERT-base: full fine-tuning, lr 5e-5, batch 8 × 2, 2 epochs |
| classical detectors | RF (300 trees, class-balanced), XGBoost (300 trees, depth 8, `hist`), MLP (StandardScaler → 256-128) |
| threads | `OMP_NUM_THREADS=1` (`MKL`, `OPENBLAS` likewise) for every GPU job; the 4-core quota otherwise starves the GPU |

SHA-256 prefixes of every subset index file are in `protocol_v5.json` (`sha16`); the subsets themselves are in `splits/v5/`.

## 1. Detection quality (Table III, §IV-A)

| result file | script · settings | log | manuscript |
|---|---|---|---|
| `detect_<dataset>_<model>_s<seed>.json` (40 files) | `32_v5_detect.py` · `QUELL_MODEL`, `QUELL_DATASETS`, `QUELL_SEED`; queue `33_v5_queue.sh` | `main_gpu0.log`, `main_gpu1.log`; Qwen2.5-0.5B Edge-IIoTset seed 42 in `part2_gpu1.log` (see run notes) | Table III; per-class F1 |
| `classic_<dataset>_v5.json`, `classic_edge_iiotset_noid.json` | `31_v5_classic.py` (RF, XGBoost, MLP × 5 seeds; Edge-IIoTset with the strict and the `noid` set) | `main_classic.log`; N-BaIoT and CICIoT2023 MLP seeds 1–4 in `part2_cpu.log` | Table III, control column |
| `detect_edge_iiotset_<model>_s<seed>_noid.json` | `32_v5_detect.py` · `QUELL_FEATSET=noid`; `42_v5_noid.sh` (ModernBERT seeds 42, 1–4; Qwen2.5-1.5B seed 42) | `part2_noid.log` | Table III, control column (transformers) |
| `class_support_rare.txt` | class counts of the evaluation subset and of `train_s42` (command in the file) | — | §IV-A (CICIoT2023 rare classes: 36 test records) |
| `edge_label_ambiguity.txt` | identical feature vectors with different labels; majority-label bound (command in the file) | — | §IV-A (strict set: 57.3% ambiguous, accuracy bound 0.779; `noid`: 10.9%, 0.987) |

## 2. Quantization and the deployed export (Table IV, §III-G, §IV-B)

| result file | script · settings | log | manuscript |
|---|---|---|---|
| `quant_edge_iiotset_qwen15_s42.json` | `43_v5_quant.py` (NF4 trained detector; FP16 merged into the de-quantized NF4 base; LLM.int8() of the merged model; full Edge-IIoTset test partition) | `part2_quant.log` | Table IV |
| `int8_flips_ambiguity.txt` | disagreements of LLM.int8() with the trained NF4 detector, split by ambiguous / unique records (command in the file) | — | §IV-B: 2,896 of the 2,902 changed predictions fall on ambiguous records; macro-F1 on unique records 0.9954 vs. 0.9953 |
| `export_report_<dataset>_s42.json` | `39_v5_export.py --dataset <d> --seed 42` (Edge-IIoTset: Qwen2.5-1.5B + 0.5B, GGUF F16/Q8_0/Q4_K_M with `QUELL_LLAMACPP=~/llama.cpp`, llama.cpp 4413a19; CICIoT2023/N-BaIoT: `--llms qwen15 --skip-gguf`) | `part2_retry.log` (Edge-IIoTset), `part2_gpu0.log` | §III-G: parity of every exported model with the detector of Table III on the device subset |

Parity on the device subset (Edge-IIoTset): RF, XGBoost, MLP ONNX vs. Python 100% identical arg-max (max |Δp| ≤ 1e-6);
ModernBERT ONNX vs. PyTorch 100%; Qwen2.5-1.5B and 0.5B merged FP16 vs. trained NF4 100%. CICIoT2023: classical 100%,
ModernBERT ONNX vs. saved bf16 predictions 99.97%, Qwen2.5-1.5B 99.94%. N-BaIoT: classical 100%, ModernBERT ONNX 100%, Qwen2.5-1.5B 99.93%. `jetson_manifest_<dataset>_s42.json`: SHA-256
of every file of the Jetson bundles.

## 3. Generalization to unseen attacks (Table VIII, §IV-D)

| result file | script · settings | log | manuscript |
|---|---|---|---|
| `generalization_<dataset>.json`, `generalization/<dataset>/*.json` (one file per fold and detector) | `34_v5_generalization.py` · `QUELL_DATASET`, `QUELL_DETS`, `QUELL_FOLDS`; queue `40_v5_queue2.sh` (steps `gen:*`) | `part2_cpu.log` (classical), `part2_gpu0.log`, `part2_gpu1.log` | Table VIII |

Folds: every Edge-IIoTset attack class (14), the seven CICIoT2023 families, the two N-BaIoT botnets. Score 1 − P(benign);
AUROC of held-out attack vs. benign; recall at 1% and 5% benign FPR, threshold from the benign validation records
(`_val`) and, for reference, from the ROC (`_roc`). Qwen2.5-1.5B is run on Edge-IIoTset and N-BaIoT only (CICIoT2023 not
queued: about 21 GPU-hours).

## 4. Robustness (Table IX, Fig. 6, §IV-E, Eq. 7)

| result file | script · settings | log | manuscript |
|---|---|---|---|
| `robustness_<dataset>_s42.json` | `35_v5_robustness.py` · `QUELL_DATASET`, `QUELL_SEED=42` | `part2_gpu0.log` (classical, ModernBERT), `part2_retry.log` and `part2_gpu0.log` (Qwen2.5-1.5B) | Table IX, Fig. 6, Eq. 7 |
| `hsj_<dataset>_s42.json`, `hsj_progress/*.jsonl` | `36_v5_hsj.py` · classical: 300 records, 50 iterations, 1,000 evaluations; transformers and the matched classical runs: 100 records, 20 iterations, 300 evaluations (`QUELL_HSJ_*` in `40_v5_queue2.sh`) | `part2_cpu.log`, `part2_gpu0.log`, `part2_gpu1.log`, `part2_retry.log` | Table IX, §IV-E |

Noise: x + ε·σ·N(0,1) on the numeric features of the device subset, ε ∈ {0, 0.1, 0.25, 0.5, 1}, σ from `train_s42`;
variants `unconstrained` and `format` (clipped to the training range widened to the clean value, integer fields
rounded). Evasion (Eq. 7): x + 0.3·σ·U(−1, 1), 20 tries, 800 attack records (rng seed 2); records predicted benign before
perturbation are excluded; Wilson 95% intervals. HSJ: only the fields an attacker controls are changed; start = closest
benign training record with the controllable fields transplanted, else ART random initialization; the adversarial
delta is clipped to the L∞ budget (0.1, 0.3, 1 σ) and the clipped record re-queried. Each file records
`clean_agreement_with_saved_preds` (99.94–100%), i.e. the detector loaded for the attack is the one of Table III.

Effect of quantization on robustness (RQ4): `46_v5_quant_robust.sh` runs `35_v5_robustness.py` with
`QUELL_DETS=qwen15@fp16,qwen15@int8` on Edge-IIoTset (seed-42 Qwen2.5-1.5B merged into the de-quantized NF4 base, plain
FP16, and that merged model under LLM.int8()); results are added to `robustness_edge_iiotset_s42.json` under
`qwen15@fp16` and `qwen15@int8` (log `part2_quant_robust.log`).

## 5. Cascade, calibration and serialization (§IV-F, R3.2, R3.5)

| result file | script · settings | log | manuscript |
|---|---|---|---|
| `cascade_<dataset>.json`, `.csv` | `37_v5_cascade.py` (from the saved prediction files; ECE, Brier; full τ sweep and fixed deferral targets; expected costs per record recomputed from the Jetson batch-1 costs by `53_v5_cascade_costs.py`, which writes `jetson/device_costs_batch1.json`) | `part2_cpu.log` | §IV-F, §IV-C, R3.5 |
| `compact_serialization.json` | `38_v5_compact.py` (token and character statistics of the full and the compact template) | `part2_cpu.log` | §III-D, R3.2 |

## 6. On-device measurements (Tables V–VII, Fig. 4)

Jetson Orin Nano Super (JetPack 6.2, R36.4.7), bundles `models/v5/jetson/<dataset>_s42/` (not committed: GGUF and ONNX
files; `jetson_manifest_<dataset>_s42.json` lists their SHA-256). Packed without `backbone_hf/` by
`scripts/49_v5_jetson_pack.py`, checked on the device with `scripts/50_v5_jetson_verify.py` (74 files, all OK), measured
with `scripts/50_v5_jetson_prep.sh` + `scripts/50_v5_jetson_run.sh` (runs `50_v5_jetson_small.py`, `50_v5_jetson_llm.py`,
`v5_jetson_power.py`) on 13–14 Dec 2026. Everything the device wrote is in `results/v5/jetson/`:

| File | Content | Manuscript |
|---|---|---|
| `clocks.txt`, `state_*.txt` | power mode (MAXN_SUPER), `jetson_clocks --show` (CPU 1.728 GHz, GPU 1.02 GHz, EMC 3.199 GHz), desktop state (inactive), memory, versions; one `state_*` per start of the run script | §III-G |
| `idle_power.json` | 60 s idle board power, no detector loaded (6.032 W) | §III-G, net energies |
| `small_<dataset>.json` | RF / XGBoost / MLP (Python and ONNX Runtime CPU) and ModernBERT (ONNX Runtime CPU): macro-F1 on the device records, batch-1 latency, batched throughput, power, gross and net energy | Table VII |
| `small_<dataset>_gpu.json` | ModernBERT, ONNX Runtime CUDA provider (onnxruntime-gpu 1.24.0 installed apart, `PYTHONPATH`) | Table VII |
| `llm_edge_iiotset_<model>_<format>_c<K>.json` | GGUF detector on 1,000 Edge-IIoTset device records (K = 1) or 300 (K = 2, 4 concurrent requests): macro-F1, agreement with the FP16 merged model, latency, power, energy, server peak memory | Tables V, VI |
| `llm_edge_iiotset_<model>_<format>_len-<dataset>_c1.json` | cost at CICIoT2023 / N-BaIoT serialized lengths (300 records; N-BaIoT as causal prefill in 512-token chunks) | Tables VI, VII |
| `server_*.log` | llama.cpp server log of each run | Table V (F16 1.5B failure) |
| `gguf_sizes.txt` | GGUF file sizes on the device | Table V |
| `tegra_watch.log` | tegrastats every 1 s for the whole session | R4.m4 diagnosis |
| `run*.log` | run-script logs (run: 13 Dec 18:38; run2: 19:38 after the reset; run3: 20:16; run4: 14 Dec 10:58 after a mains outage) | — |
| `reboot_diag_1931.txt`, `crash_server_qwen15_q4_k_m_len-nbaiot.log` | the 13 Dec 19:28 board reset: RAM 7.47/7.62 GiB and swap 3.81/3.81 GiB at the last sample, the server log up to the reset | §IV-C, R4.m4 |
| `_superseded/` | first N-BaIoT result of Qwen 1.5B Q4_K_M, which overlapped for about one minute with an accidentally started second run; re-measured (888.5 vs. 886.5 ms) | — |

Run notes. (1) 13 Dec 19:28: in the first N-BaIoT step (completion path) the llama.cpp server's host-memory prompt cache
(`--cache-ram`, default 8192 MiB) grew by about 40 MB per record (mean 1,486 tokens; slope of RAM + swap in `tegra_watch.log` 19:24:45–19:26:30 over
1.11 records/s in `crash_server_qwen15_q4_k_m_len-nbaiot.log`) until RAM and swap were full and the board
reset; the run script now passes `--cache-ram 0` on the completion path and stops a server when available memory falls
below 300 MB. (2) The pickled MLP (all datasets) does not load under the device's numpy 1.26 (`MT19937 is not a known
BitGenerator`); the MLP is measured through ONNX only. (3) 13 Dec 21:02: ModernBERT in batches of 16 N-BaIoT records
(1,680 tokens) was killed by the kernel OOM killer at 4.35 GB RSS; N-BaIoT batched throughput uses batches of 4. (4) The
Qwen 1.5B F16 detector loads but aborts on the first embedding request (CUDA out of memory, `llm_..._qwen15_f16_c1.json`);
with 2 and 4 slots and at CICIoT2023 lengths the server does not start; the completion run at N-BaIoT lengths completes. With the F16 model loaded, system memory stayed at 4.2 GiB (`tegra_watch.log`, 13 Dec
19:09:08–19:09:44) until the request.
(5) 14 Dec 10:55: mains outage during run4 start; all 36 result files parsed afterwards, run4 restarted and completed.

Tables V–VII are built from these files by `scripts/48_v5_tables.py` (`t5`, `t6`, `t7`), Fig. 4 by
`scripts/51_v5_fig4.py`.

Every number printed in the text of the manuscript (abstract, Sections III–VI, table notes, Table XI) and the method
settings of Section III are checked against these files and the code by `scripts/54_v5_verify_text.py` (191 checks;
`--manuscript <docx>` also confirms that each printed string occurs in the manuscript).

Figs. 1 and 2 (schematics; the Fig. 2 example record is the Edge-IIoTset example in `compact_serialization.json`) are
drawn by `scripts/52_v5_schematics.py` as SVG, PNG at 600 dpi and native draw.io files with the same layout.

## 7. Tables and figures from the result files
- `results/v5/tables/` — `scripts/48_v5_tables.py`, reads only the files above: `cells.json` (every cell of Tables III, IV,
  VIII, IX and X as printed), one CSV per table, `seed_summary.csv` (count, mean and s.d. of macro-F1 per dataset and
  detector) and `paired_ci.csv` (paired seed-level differences and t-based 95% intervals quoted in §IV-A).
  `python scripts/48_v5_tables.py --check` rebuilds the cells and compares them with the committed `cells.json`.
  Generalization means and minima are taken over the unrounded per-fold values.
- `figures/v5/` — `scripts/47_v5_figures.py` (Fig. 5: `generalization_{ciciot2023,nbaiot}.json`; Fig. 6:
  `robustness_*_s42.json`, `noise_format`).

## Run notes

- **9 Dec 2026.** Main run started (`33_v5_queue.sh` on both GPUs, `31_v5_classic.py` on the CPU). GPU utilization was
  about 8% because of the 4-core CPU quota; the queues were restarted with `OMP_NUM_THREADS=1`. A duplicate launch was
  stopped by process id, which also stopped Qwen2.5-0.5B Edge-IIoTset seed 42 (marked FAILED in `main_gpu1.log`); it was
  re-run on 11 Dec by `41_v5_resume.sh` (macro-F1 0.7348, `part2_gpu1.log`). The classical run was stopped on 9 Dec and
  resumed on 11 Dec; `31_v5_classic.py` skips finished runs, so only N-BaIoT and the CICIoT2023 MLP seeds 1–4 were run then.
- **11 Dec 2026.** Part 2 started with `41_v5_resume.sh` (steps 34–39 in three lines). `QUELL_SKIP=export:edge` did not
  match the full step name in the version of `40_v5_queue2.sh` used then (fixed since); the export therefore also ran on
  GPU0. The GPU host's working copy lacked `scripts/qlora_merge.py`; the steps that load a QLoRA detector for inference
  (`export:edge`, `rob:*` for Qwen2.5-1.5B, `hsj:edge-qwen`) failed with `ModuleNotFoundError` (`part2_gpu0.log`,
  `part2_gpu1.log`). Classical and ModernBERT parts of the same steps had finished and were kept.
- **12 Dec 2026.** The missing file was copied and the failed steps re-run with `44_v5_retry.sh` (`part2_retry.log`).
  At about 05:41 (host clock) the host was reset; every running process stopped. All steps were restarted with
  `45_v5_restart.sh`; each skips finished work (result files, per-fold files, HSJ progress files) and resumes training
  from its last checkpoint, so no finished computation was repeated.
- `results/v5/preds/` (saved probabilities of every detector on the evaluation set) and `models/v5/` are not committed
  (size); `results/v5/preds` is needed by `37_v5_cascade.py`.
