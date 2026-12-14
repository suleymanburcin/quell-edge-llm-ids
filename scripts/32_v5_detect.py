#!/usr/bin/env python3
"""QUELL v5 step 32 (GPU) — LLM and encoder detectors under the shared v5 protocol.

QUELL_MODEL:
  Qwen/Qwen2.5-1.5B | Qwen/Qwen2.5-0.5B | unsloth/Llama-3.2-1B   -> 4-bit QLoRA (NF4, double quant,
      bf16 compute), LoRA r=16, alpha=32, dropout 0.05 on q_proj/v_proj, trainable score head (as v4)
  answerdotai/ModernBERT-base                                    -> encoder baseline (R3.4), full fine-tuning
Same training rows (per seed), same evaluation subset and same length rule as every other detector
(scripts/quell_v5.py). The trained adapter/model is SAVED, so generalization is the only experiment that
retrains; robustness, export and on-device runs reuse this model (R3.3).
Outputs: models/v5/llm/<ds>_<tag>/  ;  results/v5/preds/<ds>_v5_<tag>.npz  ;  results/v5/detect_<ds>_<tag>.json
ENV: QUELL_MODEL, QUELL_DATASETS (comma list), QUELL_SEED, [QUELL_SER=full|compact], [QUELL_GPU=index],
     [QUELL_FEATSET=v5|noid] (noid = v4 identifier-free set, Edge-IIoTset only: R4.1 control; tag suffix _noid)
Resumable: a checkpoint every 200 steps; finished (dataset, model, seed) are skipped.
Status:  python 32_v5_detect.py --status
"""
import os, sys, json, time, gc, shutil, subprocess
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5 as q

MODEL = os.environ.get("QUELL_MODEL", "Qwen/Qwen2.5-1.5B")
DSS = os.environ.get("QUELL_DATASETS", "edge_iiotset").split(",")
SEED = int(os.environ.get("QUELL_SEED", "42"))
SER = os.environ.get("QUELL_SER", "full")
FS = os.environ.get("QUELL_FEATSET", "v5")
ENCODER = "bert" in MODEL.lower()
TAG = f"{MODEL.split('/')[-1]}_s{SEED}" + ("" if SER == "full" else f"_{SER}") + ("" if FS == "v5" else f"_{FS}")


def log(m): print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def out_json(ds): return q.resdir() / f"detect_{ds}_{TAG}.json"


if "--status" in sys.argv:
    for ds in DSS:
        p = out_json(ds)
        print(ds, json.load(open(p))["macro_f1_all"] if p.exists() else "not done")
    sys.exit(0)

if "QUELL_GPU" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QUELL_GPU"]
else:
    try:
        o = subprocess.check_output("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, text=True)
        f = [(int(x.split(",")[0]), int(x.split(",")[1])) for x in o.strip().splitlines()]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(max(f, key=lambda t: t[1])[0]); log(f"GPU free (MiB): {f}")
    except Exception as e:
        log(f"GPU selection skipped: {e}")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np, torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig,
                          TrainingArguments, Trainer)
from transformers.trainer_utils import get_last_checkpoint
from sklearn.preprocessing import LabelEncoder
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run(ds):
    if out_json(ds).exists(): log(f"{ds}/{TAG} done, skipping"); return
    q.set_all_seeds(SEED)
    df = q.load_df(ds); assert FS == "v5" or ds == "edge_iiotset", "QUELL_FEATSET=noid is defined for Edge-IIoTset only"
    feats, label = q.features(ds, df, FS); sub = q.subsets(ds)
    y = df[label].astype(str).values; classes_all = sorted(np.unique(y).tolist())
    tr_pool, _ = q.split(ds); tr = sub[f"train_s{SEED}"]; ev, dv = sub["eval"], sub["device"]
    need = np.unique(np.concatenate([tr, ev, dv]))
    r2t = q.row_to_text_fn(feats, SER)
    log(f"{ds}: serializing {len(need):,} records ({len(feats)} features, style={SER})")
    texts = np.empty(len(df), dtype=object)
    texts[need] = df.iloc[need].apply(r2t, axis=1).values
    # length sample comes from the training pool; serialize just those rows too
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    rng = np.random.default_rng(q.SUBSET_SEED); samp = rng.choice(tr_pool, min(3000, len(tr_pool)), replace=False)
    miss = samp[[texts[j] is None for j in samp]]
    if len(miss): texts[miss] = df.iloc[miss].apply(r2t, axis=1).values
    ML, lstat = q.maxlen_rule(tok, texts, tr_pool)
    le = LabelEncoder().fit(y[tr]); K = len(le.classes_)
    log(f"{ds}/{TAG}: MAX_LEN={ML} {lstat} | train={len(tr):,} eval={len(ev):,} device={len(dv):,} K={K}")

    class DS(torch.utils.data.Dataset):
        def __init__(s, idx): s.idx = idx
        def __len__(s): return len(s.idx)
        def __getitem__(s, i):
            j = s.idx[i]
            enc = tok(texts[j], truncation=True, max_length=ML, padding="max_length", return_tensors="pt")
            it = {k: v.squeeze(0) for k, v in enc.items()}
            it["labels"] = torch.tensor(int(le.transform([y[j]])[0])); return it

    if ENCODER:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K, torch_dtype=torch.float32).to("cuda")
        lr, bs, ga = 5e-5, 8, 2
    else:
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K, quantization_config=bnb, device_map={"": 0})
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
                                                 target_modules=["q_proj", "v_proj"], modules_to_save=["score"]))
        lr, bs, ga = 2e-4, 2, 8
    model.config.pad_token_id = tok.pad_token_id; model.config.use_cache = False
    ckpt = q.root() / "models" / "v5" / "ckpt" / f"{ds}_{TAG}"
    args = TrainingArguments(output_dir=str(ckpt), per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
                             num_train_epochs=q.EPOCHS, learning_rate=lr, bf16=BF16, fp16=not BF16,
                             gradient_checkpointing=not ENCODER, logging_steps=50, save_strategy="steps", save_steps=200,
                             save_total_limit=1, report_to=[], seed=SEED, data_seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=DS(tr))
    last = get_last_checkpoint(str(ckpt)) if ckpt.is_dir() else None
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    trainer.train(resume_from_checkpoint=last); t_train = time.time() - t0
    log(f"{ds}/{TAG}: training done {t_train:.0f}s")
    save_dir = q.root() / "models" / "v5" / "llm" / f"{ds}_{TAG}"
    model.save_pretrained(str(save_dir)); tok.save_pretrained(str(save_dir))
    json.dump({"base_model": MODEL, "classes": le.classes_.tolist(), "max_len": ML, "feats": feats, "ser": SER,
               "seed": SEED, "encoder": ENCODER}, open(save_dir / "quell_meta.json", "w"), indent=1)

    model.eval(); dev = next(model.parameters()).device

    def proba(idx, bsz=8):
        out = []
        order = np.argsort([len(texts[j]) for j in idx])          # length-sorted batches (faster), restored below
        for s in range(0, len(idx), bsz):
            js = idx[order[s:s + bsz]]
            enc = tok(list(texts[js]), truncation=True, max_length=ML, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
            if (s // bsz) % 500 == 0: log(f"  eval {s:,}/{len(idx):,}")
        P = np.concatenate(out); R = np.empty_like(P); R[order] = P; return R

    t1 = time.time(); P = proba(ev); t_eval = time.time() - t1; Pd = proba(dv)
    pred = le.inverse_transform(P.argmax(1))
    r = q.metrics(y[ev], pred, classes_all, proba=P, classes_model=le.classes_, benign=q.BENIGN[ds])
    r["device_subset_macro_f1"] = q.metrics(y[dv], le.inverse_transform(Pd.argmax(1)), classes_all)["macro_f1_all"]
    r.update(model=MODEL, seed=SEED, ser=SER, featset=FS, n_features=len(feats), max_len=ML, len_stats=lstat, n_train=int(len(tr)), epochs=q.EPOCHS,
             lr=lr, train_s=round(t_train), eval_s=round(t_eval),
             peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
             eval_scope="full test partition" if ds == "edge_iiotset" else "fixed stratified subset (seed 0)")
    np.savez_compressed(q.resdir() / "preds" / f"{ds}_{FS}_{TAG}.npz", eval_idx=ev, eval_proba=P.astype("float32"),
                        device_idx=dv, device_proba=Pd.astype("float32"), classes=le.classes_)
    json.dump(r, open(out_json(ds), "w"), indent=1)
    log(f"[{ds}/{TAG}] macroF1={r['macro_f1_all']} (present {r['macro_f1_present']}) acc={r['acc']} "
        f"device={r['device_subset_macro_f1']} AUROC={r.get('binary_auroc')}")
    del model, trainer; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(ckpt, ignore_errors=True)


(q.resdir() / "preds").mkdir(parents=True, exist_ok=True)
for ds in DSS:
    run(ds)
log("ALL DONE")
