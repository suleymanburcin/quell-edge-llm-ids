#!/usr/bin/env python3
"""QUELL v5 step 43 (GPU) — accuracy retention under workstation quantization (Table IV) for the v5 detector.

The Qwen2.5-1.5B detector trained by 32_v5_detect.py (QLoRA on the NF4 base, Edge-IIoTset strict feature set,
seed 42) is evaluated on the full Edge-IIoTset test partition (the v5 evaluation set) in three workstation formats:
  NF4   : the trained detector itself (adapter on the 4-bit NF4 base) — predictions saved by 32_v5_detect.py
  FP16  : adapter merged into the DE-QUANTIZED NF4 base (qlora_merge.dequantized_merge), plain FP16, no autocast
  INT8  : the same merged model loaded with bitsandbytes LLM.int8() (load_in_8bit, default threshold 6.0)
The on-device formats (GGUF Q8_0 / Q4_K_M) are derived from the same merged model by 39_v5_export.py and evaluated
on the Jetson. Same texts, same max_len and same tokenizer as in training.
Outputs: results/v5/quant_<ds>_<det>_s<seed>.json ; results/v5/preds/<ds>_v5_<tag>_{fp16,int8}.npz
ENV: QUELL_DATASET (edge_iiotset), QUELL_DET (qwen15), QUELL_SEED (42), QUELL_GPU, [QUELL_WAIT_FOR=<process pattern>]
"""
import json, os, sys, time, gc, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5 as q
import quell_v5_lib as L

DS = os.environ.get("QUELL_DATASET", "edge_iiotset")
DET = os.environ.get("QUELL_DET", "qwen15")
SEED = int(os.environ.get("QUELL_SEED", "42"))
if "QUELL_GPU" in os.environ: os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QUELL_GPU"]


def _running(pattern):
    me = os.getpid()
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) != me:
            try:
                if pattern in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore"): return True
            except OSError:
                pass
    return False


WAIT = os.environ.get("QUELL_WAIT_FOR", "")   # e.g. "42_v5_noid.sh": start only after that process has finished
if WAIT and _running(WAIT):
    L.log(f"waiting for '{WAIT}' to finish")
    while _running(WAIT): time.sleep(300)
TAG = f"{L.model_tag(DET)}_s{SEED}"
OUT = q.resdir() / f"quant_{DS}_{DET}_s{SEED}.json"
PRED = q.resdir() / "preds"

torch = L.torch_setup()
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from qlora_merge import dequantized_merge

src = L.llm_dir(DS, DET, SEED)
if not (src / "quell_meta.json").exists(): sys.exit(f"no saved detector at {src} — run 32_v5_detect.py first")
meta = json.load(open(src / "quell_meta.json"))
cls = np.asarray(meta["classes"]).astype(str); K = len(cls); ML = int(meta["max_len"])
df = q.load_df(DS); feats, label = q.features(DS, df, "v5"); y = df[label].astype(str).values
classes_all = sorted(np.unique(y).tolist()); ev = q.subsets(DS)["eval"]
texts = df.iloc[ev].apply(q.row_to_text_fn(feats, meta.get("ser", "full")), axis=1).tolist()
tok = AutoTokenizer.from_pretrained(str(src))
if tok.pad_token is None: tok.pad_token = tok.eos_token
res = L.load_json(OUT, {})
res.update(dataset=DS, detector=meta["base_model"], seed=SEED, n=int(len(ev)), max_len=ML, eval_scope="v5 evaluation set",
           source=str(src.relative_to(q.root())))


def infer(model, bs=8):
    """plain inference in the model's own dtype (no autocast)"""
    dev = next(model.parameters()).device; order = np.argsort([len(t) for t in texts]); P = []
    for b in range(0, len(texts), bs):
        js = order[b:b + bs]
        enc = tok([texts[k] for k in js], truncation=True, max_length=ML, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(): P.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    P = np.concatenate(P); R = np.empty_like(P); R[order] = P
    return R


def record(name, P, t):
    pred = cls[P.argmax(1)]
    r = q.metrics(y[ev], pred, classes_all, proba=P, classes_model=cls, benign=q.BENIGN[DS])
    r.update(nan_rows=int(np.isnan(P).any(1).sum()), eval_s=round(t),
             peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    res[name] = r; L.dump(res, OUT)
    np.savez_compressed(PRED / f"{DS}_v5_{TAG}_{name}.npz", eval_idx=ev, eval_proba=P.astype("float32"), classes=cls)
    L.log(f"[{DS}/{TAG}] {name}: macroF1={r['macro_f1_all']} acc={r['acc']} ({t:.0f}s)")
    return pred


# NF4: the trained detector (predictions saved by 32_v5_detect.py on the same evaluation set)
z = np.load(L.pred_path(DS, DET, SEED), allow_pickle=True)
assert np.array_equal(z["eval_idx"], ev), "saved NF4 predictions are not on the v5 evaluation set"
assert list(np.asarray(z["classes"]).astype(str)) == list(cls)
p_nf4 = cls[z["eval_proba"].argmax(1)]
res["nf4"] = q.metrics(y[ev], p_nf4, classes_all, proba=z["eval_proba"], classes_model=cls, benign=q.BENIGN[DS])
res["nf4"]["note"] = "trained detector (adapter on NF4 base, bf16 compute), predictions from 32_v5_detect.py"

tmp = q.root() / "models" / "v5" / "quant_tmp" / f"{DS}_{TAG}_merged"
if "fp16" not in res or "int8" not in res:
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    m = dequantized_merge(meta["base_model"], K, tok.pad_token_id, src)
    p_fp16 = record("fp16", infer(m), time.time() - t)
    m.save_pretrained(str(tmp)); del m; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    m8 = AutoModelForSequenceClassification.from_pretrained(str(tmp), device_map={"": 0},
                                                            quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    m8.config.pad_token_id = tok.pad_token_id
    p_int8 = record("int8", infer(m8.eval()), time.time() - t)
    del m8; gc.collect(); shutil.rmtree(tmp, ignore_errors=True)
    res["agreement_with_nf4"] = dict(fp16=round(float(np.mean(p_fp16 == p_nf4)), 5),
                                     int8=round(float(np.mean(p_int8 == p_nf4)), 5))
    L.dump(res, OUT)
L.log(f"-> {OUT}")
