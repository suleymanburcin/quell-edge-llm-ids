# QUELL — Quantized Edge LLM vs. Classical ML for IoT Intrusion Detection

Reproducibility package (v5.0) for the paper:

> **QUELL: An On-Device Benchmark of Quantized Edge LLMs versus Classical Machine Learning for IoT Intrusion Detection.**
> S. B. Şüyun and F. Aktürk. *(Under review, IEEE Internet of Things Journal.)*

QUELL fine-tunes decoder-only LLMs (Qwen2.5-0.5B/1.5B and Llama-3.2-1B) and the ModernBERT encoder on records serialized
as text, quantizes the decoders, deploys the fine-tuned detectors on an **NVIDIA Jetson Orin Nano Super**, and compares
them with **random-forest**, **XGBoost** and **MLP** detectors on three IoT datasets (Edge-IIoTset, CICIoT2023, N-BaIoT)
under one leakage-controlled, five-seed protocol with dataset-specific splits.

---

## Evaluation axes
1. Detection quality (macro-F1, per-class)
2. Inference latency / throughput
3. Energy per inference
4. Peak memory
5. Unknown-attack generalization (leave-one-attack-out and family hold-out)
6. Robustness (random-noise sensitivity and an attacker-constrained, format-controlled evaluation with HopSkipJump)

## Datasets
Three public IoT/IIoT datasets, each evaluated **independently** (no pooling):

| Dataset | Classes | Split strategy |
|---|---|---|
| Edge-IIoTset | 15 | per-class temporal |
| CICIoT2023 | 34 | stratified + exact dedup |
| N-BaIoT | 11 | session-grouped (`__srcfile__`) |

Raw datasets are **not** redistributed here (size and licensing). Download them from their original sources and place
them under `data/raw/`. `scripts/03_preprocess_split.ipynb` regenerates the processed tables and the versioned split
indices; `results/split_report.json` documents the exact split sizes, class distributions, and the columns dropped as
leakage-prone. On Edge-IIoTset the v4 results use the identifier-free feature set (45 features): the ten fields the
dataset authors drop before learning plus the Wireshark stream index `udp.stream`
(`scripts/quell_common.py`, `NOID_DROP`; `tcp.stream` is listed there too but is not a column of the dataset).

Files used for the reported results (downloaded by `scripts/01_download_data.ipynb`): Edge-IIoTset
`ML-EdgeIIoT-dataset.csv` (157,800 records); CICIoT2023 merged CSV release (Kaggle `akashdogra/ciciot23csv`, ≈46.7 M
records), of which `03_preprocess_split.ipynb` keeps every 31st record (1,506,018); N-BaIoT full version (Kaggle
`mkashifn/nbaiot-dataset`, 89 capture files), class-stratified random sample of 1,500,000 records (seed 42).
`03_preprocess_split.ipynb` reads the largest CSV under `data/raw/ciciot2023/`, i.e. the merged file; with only the
169 official part files present it would read a single part.
The split indices used in all runs are in `splits/`; `data/MANIFEST.md` lists the SHA-256 of every raw file and split file.

## Repository layout
```
results/      Raw experimental outputs (JSON) of the earlier versions, and results/tables/ (v3.0 tables)
results/v4/   Raw outputs of the v4 experiments — the source of truth for every number in the paper;
              PROVENANCE.md maps each file to its script, settings, log and manuscript table;
              tables/ holds Tables II-XI regenerated from the results
logs/v4/      Raw log of every v4 run (gzip); logs/v4/jetson/ for the on-device runs
results/v5/   Raw outputs of the v5 experiments (second revision; in progress); PROVENANCE.md maps each file to its
              script, settings, log and manuscript table; tables/ holds the v5 tables regenerated from the results
logs/v5/      Logs of the v5 runs (progress bars removed)
figures/v5/   Fig. 5 and Fig. 6 of the second revision (scripts/47_v5_figures.py)
splits/v5/    v5 index files: N-BaIoT file-grouped split, per-seed training subsets, fixed evaluation and device subsets
scripts/      Numbered pipeline: 00 -> 09b (original), re_* (full-context re-runs, v3), 10 -> 23 (v4), 30 -> 54 (v5),
              plus shared helpers (quell_common.py, qlora_merge.py; v5: quell_v5.py, quell_v5_lib.py)
figures/      Figures 1-6 (PNG), editable diagram sources (.drawio), and make_fig{4,5,6}.py
src/quell/    Shared helpers (deterministic seeding)
configs/      Protocol summary (seeds, paths, splits, model settings)
splits/       Split indices (train/val/test) of the three datasets, as used in all runs
data/         MANIFEST.md: SHA-256 of the raw files and of the split indices (raw data not redistributed)
docs/         Edge (Jetson) setup log
reproduce.sh  One command: regenerate derived numbers, Tables II-XI and Figures 4-6; check every table value
```

## Pipeline

| Step | Script | Output |
|---|---|---|
| Hardware probe | `scripts/00_probe_hardware.py` | — |
| Download raw data | `scripts/01_download_data.ipynb` (files used for the results); `scripts/01_download_verify.ipynb` (official sources, for checking) | raw-data manifest |
| Inspect | `scripts/02_inspect_data.ipynb` | — |
| Preprocess + leakage-safe split | `scripts/03_preprocess_split.ipynb` | `results/split_report.json` |
| Classical baselines (full-train) | `scripts/04_baseline_ml.ipynb` | `results/baseline_report.json` |
| LLM fine-tuning (feature-to-text + (Q)LoRA) | `scripts/05_*` | `results/llm_report.json` |
| Multi-seed comparison (Edge-IIoTset) | `scripts/05_5_multiseed_edge.ipynb` | `results/multiseed_report.json` |
| Matched baselines (CICIoT2023, N-BaIoT) | `scripts/05_6_baseline_matched.ipynb` | `results/baseline_matched_report.json` |
| Quantization + accuracy retention | `scripts/06_quantize_save.ipynb` | `results/quant_report.json` |
| On-device cost (FP16, Jetson) | `scripts/07_jetson_bench.py` | `results/jetson_fp16.json`, `jetson_llama_power.json`, `jetson_rf_cpu.json` |
| Unknown-attack generalization | `scripts/08_generalization_unseen.ipynb`, `08b_*`, `08c_*` | `results/generalization_report*.json` |
| Adversarial robustness | `scripts/09_adversarial.ipynb`, `09b_adversarial_nbaiot.ipynb` | `results/adversarial_report*.json` |
| Full-context re-runs (v3) | `scripts/re_05_4_detection.py`, `re_05_5_multiseed_edge.py`, `re_06_quantize.py`, `re_08_generalization.py`, `re_09_adversarial.py`, `re_09b_adversarial_nbaiot.py` | `results/*_fullctx.json` |
| Identifier-field control | `scripts/10_leakage_check.py` | `results/v4/leakage_check_edge_iiotset.json` |
| Token-length statistics | `scripts/11_token_stats.py` | `results/v4/token_stats.json` |
| Detection quality (seeds, Qwen2.5-0.5B, Llama-3.2-1B) | `scripts/12_detection.py` | `results/v4/llm_report_fullctx_*.json` |
| Fine-tuning, quantization retention, export | `scripts/13_quantize_export.py` (+ `qlora_merge.py`) | `results/v4/quant_retention_*.json` |
| GGUF conversion and evaluation | `scripts/14_gguf_make.sh`, `14_gguf_eval.py`, `14_gguf_run.sh` | `results/v4/gguf*/` |
| Unknown-attack generalization | `scripts/15_generalization.py` | `results/v4/generalization_*.json` |
| Random-noise sensitivity | `scripts/16_adversarial.py` | `results/v4/adversarial_*.json` |
| Attacker-constrained evaluation | `scripts/17_constrained_attack.py` | `results/v4/constrained_attack_*.json` |
| Jetson bundle | `scripts/18_jetson_bundle.py` | `results/v4/jetson_bundle_summary.json` |
| On-device measurements (Jetson) | `scripts/19_jetson_run.sh`, `19_jetson_classic_cost.py` | `results/v4/jetson/*.json` |
| On-device summary | `scripts/20_jetson_summary.py` | `results/v4/jetson/jetson_summary.json` |
| Derived statistics | `scripts/21_derived_stats.py` | `results/v4/derived_stats.json` |
| Table check | `scripts/22_verify_numbers.py` | — |
| Tables II–XI | `scripts/23_make_tables.py` | `results/v4/tables/*.csv` |

Exact environment variables and the log of each v4 run: `results/v4/PROVENANCE.md`.

**v5 pipeline (second revision, in progress).** One protocol for every detector and every test: strict Edge-IIoTset
feature set (41 features), five seeds, class-capped training subsets, one fixed evaluation set per dataset, a
file-grouped N-BaIoT split with every class in test, one maximum-length rule, and the deployed models exported from the
very detectors of Table III. Settings and run notes: `results/v5/PROVENANCE.md`.

| Step | Script | Output (`results/v5/`) |
|---|---|---|
| N-BaIoT split, subsets, protocol | `scripts/30_v5_prepare.py` | `protocol_v5.json`, `nbaiot_split_v5_files.json`, `splits/v5/` |
| Classical detectors (RF, XGBoost, MLP) | `scripts/31_v5_classic.py` | `classic_*.json` |
| Transformer detectors (QLoRA LLMs, ModernBERT) | `scripts/32_v5_detect.py`, queue `33_v5_queue.sh` | `detect_*.json` |
| Unseen-attack generalization | `scripts/34_v5_generalization.py` | `generalization_*.json`, `generalization/` |
| Random noise and constrained evasion (Eq. 7) | `scripts/35_v5_robustness.py` | `robustness_*_s42.json` |
| HopSkipJump, budget-constrained | `scripts/36_v5_hsj.py` | `hsj_*_s42.json`, `hsj_progress/` |
| Cascade and calibration | `scripts/37_v5_cascade.py` | `cascade_*.json`, `.csv` |
| Serialization length statistics | `scripts/38_v5_compact.py` | `compact_serialization.json` |
| Jetson bundle with parity checks (ONNX, GGUF) | `scripts/39_v5_export.py` | `export_report_*_s42.json` |
| Queues for steps 34–39 | `scripts/40_v5_queue2.sh` | — |
| Resume, transformer `noid` control, quantization retention | `scripts/41_v5_resume.sh`, `42_v5_noid.sh`, `43_v5_quant.py` | `detect_*_noid.json`, `quant_*.json` |
| Re-run of failed steps, restart after a host reset | `scripts/44_v5_retry.sh`, `45_v5_restart.sh` | — |
| Robustness at FP16 and INT8 (RQ4) | `scripts/46_v5_quant_robust.sh` (runs `35_v5_robustness.py`) | `robustness_edge_iiotset_s42.json` |
| Fig. 5 and Fig. 6 (from the result files above) | `scripts/47_v5_figures.py` | `figures/v5/fig5_generalization.png`, `fig6_noise.png` |
| Tables III–X and the paired seed differences (from the result files above; `--check` compares with the committed cells) | `scripts/48_v5_tables.py` | `results/v5/tables/` |
| Device bundles for the Jetson, without the unused Hugging Face weights (GPU host) | `scripts/49_v5_jetson_pack.py` | three tar parts |
| Fig. 4 (cost–accuracy on the Jetson, from `results/v5/jetson`) | `scripts/51_v5_fig4.py` | `figures/v5/fig4_cost_accuracy.png` |
| Fig. 1 (pipeline) and Fig. 2 (feature-to-text encoding, example record from `results/v5/compact_serialization.json`) as SVG schematics | `scripts/52_v5_schematics.py` | `figures/v5/fig1_pipeline.{svg,png,drawio}`, `fig2_feature_to_text.{svg,png,drawio}` |
| Expected on-device cost of the cascades from the Jetson batch-1 costs (updates `cascade_*.json/.csv`) | `scripts/53_v5_cascade_costs.py` | `results/v5/jetson/device_costs_batch1.json` |
| Check of every number printed in the text (abstract, Sections III–VI, table notes, Table XI) and of the method settings against the result files and the code (191 checks) | `scripts/54_v5_verify_text.py` | — |
| On-device measurements (Jetson Orin Nano Super): state, idle power, RF/XGBoost/MLP/ModernBERT, Qwen 1.5B/0.5B GGUF F16/Q8_0/Q4_K_M accuracy and cost, concurrency, CICIoT2023 and N-BaIoT lengths | `scripts/50_v5_jetson_prep.sh`, `50_v5_jetson_verify.py`, `50_v5_jetson_run.sh` (runs `50_v5_jetson_small.py`, `50_v5_jetson_llm.py`, `v5_jetson_power.py`) | `results/v5/jetson/` |

## Results at a glance (v5)

Macro-F1 is the five-seed mean (Table III); on-device values are batch-1 latency / energy net of idle power per
Edge-IIoTset record on the Jetson (Table VII).

| Axis | Random forest / XGBoost / MLP | ModernBERT | Qwen2.5-1.5B |
|---|---|---|---|
| Macro-F1, Edge-IIoTset (41 features) | 0.737 / **0.749** / 0.732 | 0.741 | 0.740 |
| Macro-F1, CICIoT2023 | 0.768 / 0.772 / 0.593 | **0.819** | 0.804 |
| Macro-F1, N-BaIoT | 0.995 / **0.996** / 0.862 | 0.993 | **0.996** |
| On-device latency / net energy (ONNX Runtime; GPU for the transformers) | 0.04 ms / 0.18 mJ, 0.06 ms / 0.29 mJ, 0.06 ms / 0.07 mJ | 79 ms / 1.15 J | 240 ms / 2.68 J (Q8_0) |
| Unknown-attack mean AUROC, CICIoT2023 (7 families) | 0.945 / 0.936 / 0.876 | **0.961** | — |
| Macro-F1 under format-preserving noise, ε = 0.1 (Edge-IIoTset) | 0.51 / 0.46 / **0.59** | 0.35 | 0.25 |
| Random-search evasion (Edge-IIoTset / CICIoT2023) | ≤ 1% | ≤ 1% | 11.0% / 17.2% |

On Edge-IIoTset 57.3% of the test records share their exact feature vector with a record of another class, which bounds
accuracy at 0.779, so every detector ends at the same level; the transformers' lead on CICIoT2023 comes from seven rare
classes. The Qwen2.5-1.5B detector needs about 3,800 times the latency and 9,200 times the net energy of XGBoost per
record; at F16 it loads on the 8 GB board but its first request runs out of GPU memory, whereas Qwen2.5-0.5B runs
unquantized. A cascade in which XGBoost defers 10% of the CICIoT2023 records to ModernBERT reaches 0.820 macro-F1 at
5.9 ms and 82 mJ per record. Constrained HopSkipJump (≤ 1σ, 300 records) evades XGBoost for 45.7% and 92.7% of the
CICIoT2023 and N-BaIoT records.

## Reproducing the paper's tables and figures

Every reported number derives from the committed result files. No GPU, dataset download or training is needed:

```
pip install numpy pandas scipy matplotlib
bash reproduce.sh          # v5.0 (this revision)
bash reproduce.sh v4       # v4.0
```

For v5.0, `reproduce.sh` rebuilds Tables III–X (`results/v5/tables/`) from `results/v5/` with
`scripts/48_v5_tables.py --check`, which compares every printed cell with `cells.json`, and redraws Figs. 4–6
(`scripts/51_v5_fig4.py`, `scripts/47_v5_figures.py`). `scripts/54_v5_verify_text.py` then checks every number printed in the text of the manuscript
(191 checks: abstract, Sections III–VI, table notes, Table XI) and the method settings of Section III against the
result files and the code. Figs. 1 and 2 are schematics drawn by
`scripts/52_v5_schematics.py`; Table I compares published studies and is not derived from results. `results/v5/PROVENANCE.md`
maps every result file to its script, settings and log. `bash reproduce.sh v4` regenerates the v4.0 tables and runs
that version's 103 checks; the table below lists the v4.0 scripts.

| RQ | Question | Table / Figure | Raw results from |
|---|---|---|---|
| RQ1 | Detection quality vs. classical ML | Table III | `10`, `12`, `21` |
| RQ2 | On-device cost (latency / energy / memory) | Tables V–VII, Fig. 4 | `07` (Table V), `13`, `14`, `18`, `19`, `20` |
| RQ3 | Unknown-attack generalization | Table VIII, Fig. 5 | `15` |
| RQ4 | Robustness and the effect of quantization | Tables IX–X, Fig. 6 | `16`, `17` |
| — | Accuracy retention under quantization | Table IV | `13` |

To regenerate the raw results from scratch, download the three datasets into `data/raw/`, run
`scripts/03_preprocess_split.ipynb`, then the numbered scripts with the settings listed in `results/v5/PROVENANCE.md`
(v5.0: steps 30–52; on the Jetson `scripts/50_v5_jetson_prep.sh` and `50_v5_jetson_run.sh`) or
`results/v4/PROVENANCE.md` (v4.0).
v4.0 on the Jetson: build the bundle with `scripts/18_jetson_bundle.py` on the GPU host, copy it to the device and run
`bash scripts/19_jetson_run.sh` (MAXN_SUPER, `jetson_clocks`, desktop stopped); it builds llama.cpp at the export commit.

## Version history
- **v5.0** (second revision) — results in `results/v5/`, scripts 30–52: strict Edge-IIoTset feature
  set (the TCP sequence, acknowledgment and checksum fields removed in addition), one protocol and one fixed evaluation
  set for every detector, five seeds, a file-grouped N-BaIoT split with every class in test, ModernBERT and an MLP as
  further baselines, a corrected evasion protocol (Eq. 7) and a budget-constrained HopSkipJump, a cascade with
  calibration, and deployed models that are the detectors of the accuracy table (parity checked). On the Jetson
  (`results/v5/jetson/`): Qwen2.5-0.5B/1.5B at F16, Q8_0 and Q4_K_M, RF/XGBoost/MLP and ModernBERT in ONNX Runtime
  (CPU; ModernBERT also on the GPU), energy net of idle power, concurrency, all three serialized lengths.
- **v4.0** — results in `results/v4/`, scripts 10–23. Changes: identifier-free Edge-IIoTset features (the eleven
  session-identifying fields lifted the tree ensembles to 0.97–0.99 macro-F1); the fine-tuned detector itself
  (QLoRA adapter merged into the de-quantized base, converted to GGUF, run with its trained head) measured on the Jetson
  at the real prompt length of each dataset, instead of the base model with 256-token inputs; the trained classical
  detectors profiled on the same device (scikit-learn, ONNX Runtime, native XGBoost); additional seeds, Qwen2.5-0.5B and
  Llama-3.2-1B; XGBoost and CICIoT2023 added to the generalization, robustness and cost analyses; an
  attacker-constrained, format-controlled robustness evaluation with HopSkipJump at FP16, INT8 and NF4.
- **v3.0** — full-context re-runs (`scripts/re_*`, `results/*_fullctx.json`); v2 had truncated the serialized flows at
  256–512 tokens. `scripts/reproduce_tables.py` regenerates the v3.0 tables (`results/tables/`).
- **v2** — original pipeline (`scripts/00`–`09b`, `results/*.json` without suffix).

Earlier result files are kept unchanged for provenance.

## Reproducibility notes
- Dataset-specific splits: per-class temporal (Edge-IIoTset), class-stratified after exact deduplication (CICIoT2023),
  grouped by capture file (N-BaIoT).
- Primary metric macro-F1; label-dependent preprocessing is fit on the training partition only; categorical codes are a
  label-free mapping over all records.
- Fixed seeds; split indices versioned to disk; each dataset evaluated separately.
- Head-to-head detectors trained under a matched, balanced regime; ± values are sample standard deviations over seeds.
- **Training hardware:** HPC node with 2× NVIDIA RTX A5500.
- **Edge hardware:** NVIDIA Jetson Orin Nano Super (8 GB), JetPack 6.2, MAXN_SUPER with `jetson_clocks`; board power via
  `tegrastats` (VDD_IN). Quantized inference uses llama.cpp built from source (`sm_87`); the standard
  `bitsandbytes`/`torchao` INT8/4-bit paths do not load on this Tegra + torch 2.5 stack (see `docs/jetson_setup_log.md`).

## Environment
```
pip install -r requirements.txt
```
GPU host: Python 3.13, PyTorch 2.11 (CUDA 12.8), Transformers 5.14, PEFT, bitsandbytes, scikit-learn 1.9, XGBoost 3.3,
Adversarial Robustness Toolbox 1.20.1. Jetson: JetPack 6.2 (L4T R36.4.7), JetPack PyTorch wheel, llama.cpp commit 4413a19
(CUDA, sm_87), scikit-learn 1.7.2, XGBoost 3.2.0, ONNX Runtime 1.23.2 (CPU) and onnxruntime-gpu 1.24.0 (CUDA, v5).

## Citation
See `CITATION.cff`.

## License
Code is released under the MIT License (see `LICENSE`). The datasets remain under their original licenses.
