#!/usr/bin/env python3
"""QUELL v5 step 39 (GPU host) — export the SAVED v5 detectors for the Jetson (reviewer R3.3: the deployed models are
the trained models, no retraining).

Bundle: models/v5/jetson/<ds>_s<seed>/
  qwen15/, qwen05/   decoder LLM detectors (Qwen2.5-1.5B, Qwen2.5-0.5B; 0.5B: requested seed if present, else the first
                     available seed — recorded in export_report.json):
       - QLoRA adapter merged into the DE-QUANTIZED NF4 base (qlora_merge.dequantized_merge: identical NF4 config as in
         training, de-quantize, FP16, merge). Merging into the original full-precision base is NOT used (v4 showed it
         changes the trained function).
       - backbone_hf/      merged decoder saved as a causal LM (FP16)      -> GGUF
       - head.npy          trained score head (K x H, no bias), applied to the last-token hidden state
       - model-f16.gguf, model-q8_0.gguf, model-q4_k_m.gguf (llama.cpp convert_hf_to_gguf.py + llama-quantize, if
         QUELL_LLAMACPP points to a llama.cpp checkout with build/bin/llama-quantize), llama_cpp_commit.txt
       - subset.jsonl      the v5 on-device subset: i, text, ids (truncated to max_len), label, hf_fp16_pred
                           (merged FP16 model, plain FP16, no autocast) and nf4_pred (prediction saved by 32)
       - meta.json         classes, classes_all, max_len, model, dataset, seed, ser, feats (14_gguf_eval.py compatible)
       - parity: merged FP16 vs the trained NF4+adapter detector (saved by 32) on the on-device subset: macro-F1 of each,
         fraction of identical argmax predictions, plus head sanity (hidden @ head vs classifier logits)
  classic/           rf / xgb / mlp of this seed (saved by 31): <det>.joblib (copy), xgb.json (native), <det>.onnx
                     (skl2onnx; XGBoost via onnxmltools), X_device.npy (float32 q.numeric_matrix rows), y_device.npy,
                     device_idx.npy, classes.json. Parity: ONNX Runtime vs the Python model on the on-device subset.
                     NOTE: the v5 models predict label INDICES (trained on LabelEncoder codes); map with classes.json.
  modernbert/        the fully fine-tuned ModernBERT (saved by 32) exported with torch.onnx (opset 17, eager attention,
                     dynamic batch/sequence), tokenizer/, parity ONNX Runtime vs PyTorch-FP32 and vs the saved preds.
  scripts/           14_gguf_eval.py, quell_common.py (GGUF evaluation on the device)
  export_report.json, manifest.json (SHA-256 and size of every file in the bundle)
Parity numbers are reported as measured; nothing is assumed identical.

ENV/ARGS: --dataset (edge_iiotset) --seed (42) --llms qwen15,qwen05 --classic rf,xgb,mlp --encoder modernbert
          --skip-gguf --skip-llm --skip-encoder --skip-classic --parity-n N (0 = whole device subset) --dry-run
          QUELL_LLAMACPP (llama.cpp dir), QUELL_GPU, OMP_NUM_THREADS (ORT / llama-quantize threads), QUELL_KEEP_MERGED=1
"""
import os, sys, json, time, shutil, argparse, subprocess, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np
import quell_v5 as q

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default=os.environ.get("QUELL_DATASET", "edge_iiotset"))
ap.add_argument("--seed", type=int, default=int(os.environ.get("QUELL_SEED", "42")))
ap.add_argument("--llms", default="qwen15,qwen05")
ap.add_argument("--classic", default="rf,xgb,mlp")
ap.add_argument("--encoder", default="modernbert")
ap.add_argument("--skip-gguf", action="store_true"); ap.add_argument("--skip-llm", action="store_true")
ap.add_argument("--skip-encoder", action="store_true"); ap.add_argument("--skip-classic", action="store_true")
ap.add_argument("--parity-n", type=int, default=0)
ap.add_argument("--opset", type=int, default=17)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
DS, SEED = a.dataset, a.seed
OUT = q.root() / "models" / "v5" / "jetson" / f"{DS}_s{SEED}"
LCPP = os.environ.get("QUELL_LLAMACPP", "")
llms = [d for d in a.llms.split(",") if d] if not a.skip_llm else []
classic = [d for d in a.classic.split(",") if d] if not a.skip_classic else []
encoder = a.encoder if (a.encoder and not a.skip_encoder) else None


def pick_seed(det):
    if L.detector_available(DS, det, SEED): return SEED
    for s in q.SEEDS:
        if L.detector_available(DS, det, s): return s
    return None


def llama_tools():
    if not LCPP: return None, None
    conv = Path(LCPP) / "convert_hf_to_gguf.py"
    qb = next((p for p in (Path(LCPP) / "build" / "bin" / "llama-quantize", Path(LCPP) / "llama-quantize") if p.exists()), None)
    return (conv if conv.exists() else None), qb


plan = dict(out=str(OUT), dataset=DS, seed=SEED,
            llms={d: pick_seed(d) for d in llms}, classic={d: L.classic_path(DS, d, SEED).exists() for d in classic},
            encoder={encoder: pick_seed(encoder)} if encoder else {}, llama_cpp=dict(dir=LCPP or None,
            convert=str(llama_tools()[0]) if llama_tools()[0] else None, quantize=str(llama_tools()[1]) if llama_tools()[1] else None),
            skip_gguf=a.skip_gguf, parity_n=a.parity_n or "device subset")
L.log("plan: " + json.dumps(plan, indent=1))
if a.dry_run:
    for mod in ("skl2onnx", "onnxmltools", "onnxruntime", "onnx", "torch", "transformers", "peft", "bitsandbytes"):
        try:
            __import__(mod); ok = "ok"
        except Exception as e:
            ok = f"MISSING ({type(e).__name__})"
        print(f"  {mod:14s} {ok}")
    sys.exit(0)

OUT.mkdir(parents=True, exist_ok=True)
if (encoder or llms) and "CUDA_VISIBLE_DEVICES" not in os.environ: L.select_gpu()   # before torch/CUDA initialise
df = q.load_df(DS); feats, label = q.features(DS, df, "v5"); sub = q.subsets(DS)
y = np.asarray(df[label].astype(str).to_numpy(), dtype=str); classes_all = sorted(np.unique(y).tolist())
dv = sub["device"]
if a.parity_n and a.parity_n < len(dv): dv_par = L.stratified(dv, y, a.parity_n, q.SUBSET_SEED)
else: dv_par = dv
REP = OUT / "export_report.json"
rep = L.load_json(REP, {}); rep.update(dataset=DS, seed=SEED, n_device=int(len(dv)), n_parity=int(len(dv_par)),
                                       feats=feats, classes_all=classes_all, ort_threads=L.NTHREADS)
save = lambda: L.dump(rep, REP)


def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = L.NTHREADS; so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


# ------------------------------------------------------------------ classical -> ONNX
if classic:
    cd = OUT / "classic"; cd.mkdir(exist_ok=True)
    X = q.numeric_matrix(df, feats); Xd = X[dv]
    np.save(cd / "X_device.npy", Xd); np.save(cd / "y_device.npy", y[dv].astype(str)); np.save(cd / "device_idx.npy", dv)
    rep.setdefault("classic", {})
    for det in classic:
        if not L.classic_path(DS, det, SEED).exists(): L.log(f"classic {det}: model missing, skip"); continue
        m = L.ClassicDet(DS, det, SEED); shutil.copy2(m.path, cd / f"{det}.joblib")
        json.dump(dict(classes=m.classes.tolist(), classes_all=classes_all, features=feats, featset="v5", seed=SEED,
                       output="label index into classes"), open(cd / "classes.json", "w"), indent=1)
        r = dict(source=str(m.path.relative_to(q.root())))
        Pref = m.proba(Xd); pref = m.classes[Pref.argmax(1)]
        r["python_macro_f1_device"] = L.macro_f1(y[dv], pref, classes_all)
        try:
            if det == "xgb":
                m.model.save_model(str(cd / "xgb.json"))
                import onnxmltools
                from onnxmltools.convert.common.data_types import FloatTensorType as MFloat
                onx = onnxmltools.convert_xgboost(m.model, initial_types=[("input", MFloat([None, Xd.shape[1]]))],
                                                  target_opset=15)
            else:
                from skl2onnx import to_onnx
                est = m.model.steps[-1][1] if hasattr(m.model, "steps") else m.model
                onx = to_onnx(m.model, Xd[:1], target_opset=15, options={id(est): {"zipmap": False}})
            p = cd / f"{det}.onnx"; open(p, "wb").write(onx.SerializeToString())
            sess = ort_session(p); outs = sess.run(None, {sess.get_inputs()[0].name: Xd})
            Po = next(o for o in outs if getattr(o, "ndim", 0) == 2 and o.shape[1] == len(m.classes))
            po = m.classes[np.asarray(Po).argmax(1)]
            r.update(onnx=p.name, onnx_macro_f1_device=L.macro_f1(y[dv], po, classes_all),
                     identical_argmax_fraction=round(float(np.mean(po == pref)), 5), n=int(len(dv)),
                     n_disagree=int(np.sum(po != pref)), max_abs_proba_diff=round(float(np.max(np.abs(np.asarray(Po) - Pref))), 6))
        except Exception as e:
            r["onnx_error"] = f"{type(e).__name__}: {e}"
        rep["classic"][det] = r; save(); L.log(f"classic {det}: {r}")

# ------------------------------------------------------------------ encoder -> ONNX
if encoder:
    es = pick_seed(encoder)
    if es is None:
        L.log(f"{encoder}: no saved model for {DS}, skip")
    else:
        torch = L.torch_setup()
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        src = L.llm_dir(DS, encoder, es); meta = json.load(open(src / "quell_meta.json"))
        ed = OUT / encoder; ed.mkdir(exist_ok=True)
        tok = AutoTokenizer.from_pretrained(str(src)); tok.save_pretrained(str(ed / "tokenizer"))
        kw = dict(torch_dtype=torch.float32)
        try:
            mdl = AutoModelForSequenceClassification.from_pretrained(str(src), attn_implementation="eager", **kw)
        except Exception:
            mdl = AutoModelForSequenceClassification.from_pretrained(str(src), **kw)
        if hasattr(mdl.config, "reference_compile"): mdl.config.reference_compile = False
        mdl.eval()
        ML = int(meta["max_len"]); cls = np.asarray(meta["classes"]).astype(str)
        r2t = q.row_to_text_fn(feats, meta.get("ser", "full"))
        texts = df.iloc[dv_par].apply(r2t, axis=1).tolist()
        r = dict(seed_used=es, seed_requested=SEED, source=str(src.relative_to(q.root())), max_len=ML, opset=a.opset)
        p = ed / "model.onnx"
        try:
            ex = tok(texts[:2], truncation=True, max_length=ML, padding=True, return_tensors="pt")
            kw_exp = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=a.opset,
                          do_constant_folding=True, dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                                                  "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}})
            with torch.no_grad():
                try:      # TorchScript exporter (torch >= 2.9 defaults to the dynamo exporter)
                    torch.onnx.export(mdl, (ex["input_ids"], ex["attention_mask"]), str(p), dynamo=False, **kw_exp)
                except TypeError:
                    torch.onnx.export(mdl, (ex["input_ids"], ex["attention_mask"]), str(p), **kw_exp)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            mt = mdl.to(dev); sess = ort_session(p)
            pt, po = [], []
            for s in range(0, len(texts), 16):
                enc = tok(texts[s:s + 16], truncation=True, max_length=ML, padding=True, return_tensors="pt")
                with torch.no_grad():
                    pt.append(mt(**{k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}).logits.float().cpu().numpy())
                for k in range(enc["input_ids"].shape[0]):     # batch 1 through ORT (deployment setting, no padding)
                    n = int(enc["attention_mask"][k].sum())
                    po.append(sess.run(None, {"input_ids": enc["input_ids"][k:k + 1, :n].numpy().astype(np.int64),
                                              "attention_mask": enc["attention_mask"][k:k + 1, :n].numpy().astype(np.int64)})[0])
            pt = np.concatenate(pt); po = np.concatenate(po)
            a_t, a_o = cls[pt.argmax(1)], cls[po.argmax(1)]
            r.update(onnx=p.name, torch_fp32_macro_f1=L.macro_f1(y[dv_par], a_t, classes_all),
                     onnx_macro_f1=L.macro_f1(y[dv_par], a_o, classes_all),
                     identical_argmax_onnx_vs_torch=round(float(np.mean(a_t == a_o)), 5),
                     max_abs_logit_diff=round(float(np.max(np.abs(pt - po))), 5), n=int(len(dv_par)))
            pp = L.pred_path(DS, encoder, es)
            if pp.exists():
                z = np.load(pp, allow_pickle=True); pos = {int(j): k for k, j in enumerate(z["device_idx"])}
                saved = np.asarray(z["classes"]).astype(str)[z["device_proba"].argmax(1)][[pos[int(j)] for j in dv_par]]
                r.update(saved_preds_macro_f1=L.macro_f1(y[dv_par], saved, classes_all),
                         identical_argmax_onnx_vs_saved_bf16=round(float(np.mean(a_o == saved)), 5))
            json.dump(dict(classes=cls.tolist(), classes_all=classes_all, max_len=ML, model=meta["base_model"], seed=es,
                           ser=meta.get("ser", "full"), feats=feats), open(ed / "meta.json", "w"), indent=1)
        except Exception as e:
            r["onnx_error"] = f"{type(e).__name__}: {e}"
        rep["encoder"] = {encoder: r}; save(); L.log(f"{encoder}: {r}")
        del mdl; gc.collect()

# ------------------------------------------------------------------ decoder LLMs: merge, head, GGUF
for det in llms:
    s = pick_seed(det)
    if s is None: L.log(f"{det}: no saved adapter for {DS}, skip"); rep.setdefault("llms", {})[det] = "missing"; save(); continue
    torch = L.torch_setup()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qlora_merge import dequantized_merge
    src = L.llm_dir(DS, det, s); meta = json.load(open(src / "quell_meta.json"))
    ld = OUT / det; ld.mkdir(exist_ok=True); r = dict(seed_used=s, seed_requested=SEED, source=str(src.relative_to(q.root())),
                                                      base_model=meta["base_model"], merge="dequantized NF4 base (qlora_merge.dequantized_merge)")
    t0 = time.time()
    if not (ld / "backbone_hf").exists() or not (ld / "head.npy").exists() or not (ld / "subset.jsonl").exists():
        tok = AutoTokenizer.from_pretrained(str(src))
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        cls = np.asarray(meta["classes"]).astype(str); K = len(cls); ML = int(meta["max_len"])
        m = dequantized_merge(meta["base_model"], K, tok.pad_token_id, src)
        if os.environ.get("QUELL_KEEP_MERGED") == "1": m.save_pretrained(str(ld / "merged_hf")); tok.save_pretrained(str(ld / "merged_hf"))
        assert getattr(m.score, "bias", None) is None, "score head has a bias; 14_gguf_eval.py assumes none"
        head = m.score.weight.detach().float().cpu().numpy(); np.save(ld / "head.npy", head)
        r2t = q.row_to_text_fn(feats, meta.get("ser", "full"))
        texts = df.iloc[dv].apply(r2t, axis=1).tolist()
        # merged FP16 predictions (plain FP16, no autocast)
        dev = next(m.parameters()).device; order = np.argsort([len(t) for t in texts]); P = []
        for b in range(0, len(texts), 8):
            js = order[b:b + 8]
            enc = tok([texts[k] for k in js], truncation=True, max_length=ML, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad(): P.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
        P = np.concatenate(P); Pf = np.empty_like(P); Pf[order] = P; p_fp16 = cls[Pf.argmax(1)]
        r["hf_fp16_nan_rows"] = int(np.isnan(Pf).any(1).sum())
        pp = L.pred_path(DS, det, s); p_nf4 = None
        if pp.exists():
            z = np.load(pp, allow_pickle=True)
            if np.array_equal(z["device_idx"], dv): p_nf4 = np.asarray(z["classes"]).astype(str)[z["device_proba"].argmax(1)]
        r["parity_merged_fp16_vs_trained_nf4"] = dict(
            n=int(len(dv)), merged_fp16_macro_f1=L.macro_f1(y[dv], p_fp16, classes_all),
            trained_nf4_macro_f1=L.macro_f1(y[dv], p_nf4, classes_all) if p_nf4 is not None else None,
            identical_argmax_fraction=round(float(np.mean(p_fp16 == p_nf4)), 5) if p_nf4 is not None else None,
            note="trained NF4 predictions are the ones saved by 32_v5_detect.py (bf16 autocast)")
        # head sanity on 4 rows: last-token hidden @ head == logits
        js = order[:4]
        enc = tok([texts[k] for k in js], truncation=True, max_length=ML, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            lg = m(**enc).logits.float().cpu().numpy(); hs = m.model(**enc).last_hidden_state.float().cpu().numpy()
        last = enc["attention_mask"].sum(1).cpu().numpy() - 1
        r["head_sanity_max_abs_diff"] = float(np.abs(lg - np.stack([hs[k, last[k]] @ head.T for k in range(len(js))])).max())
        if tok.padding_side != "right": r["warning_padding_side"] = tok.padding_side
        # backbone as causal LM for GGUF
        causal = AutoModelForCausalLM.from_pretrained(meta["base_model"], torch_dtype=torch.float16)
        causal.model.load_state_dict({k: v.to("cpu") for k, v in m.model.state_dict().items()}, strict=True)
        causal.save_pretrained(str(ld / "backbone_hf")); tok.save_pretrained(str(ld / "backbone_hf"))
        with open(ld / "subset.jsonl", "w") as f:
            for k, j in enumerate(dv):
                f.write(json.dumps({"i": int(j), "text": texts[k], "ids": tok(texts[k], truncation=True, max_length=ML)["input_ids"],
                                    "label": str(y[j]), "hf_fp16_pred": str(p_fp16[k]),
                                    "nf4_pred": str(p_nf4[k]) if p_nf4 is not None else None}) + "\n")
        json.dump(dict(classes=cls.tolist(), classes_all=classes_all, max_len=ML, model=meta["base_model"], dataset=DS, seed=s,
                       ser=meta.get("ser", "full"), feats=feats, merge="dequantized NF4"), open(ld / "meta.json", "w"), indent=1)
        del m, causal; gc.collect(); torch.cuda.empty_cache()
    else:
        r.update({k: v for k, v in (rep.get("llms", {}).get(det) or {}).items() if k not in r})
        L.log(f"{det}: backbone/head/subset already exported, reusing")
    # GGUF
    conv, qbin = llama_tools()
    if a.skip_gguf:
        r["gguf"] = "skipped (--skip-gguf)"
    elif not conv or not qbin:
        r["gguf"] = f"skipped: QUELL_LLAMACPP not set or incomplete ({LCPP or 'unset'}); run scripts/14_gguf_make.sh {ld}"
    else:
        g = {}
        f16 = ld / "model-f16.gguf"
        if not f16.exists():
            subprocess.run([sys.executable, str(conv), str(ld / "backbone_hf"), "--outtype", "f16", "--outfile", str(f16)], check=True)
        for qt, fn in (("Q8_0", "model-q8_0.gguf"), ("Q4_K_M", "model-q4_k_m.gguf")):
            if not (ld / fn).exists():
                subprocess.run([str(qbin), str(f16), str(ld / fn), qt, str(L.NTHREADS)], check=True)
            g[qt] = fn
        try:
            c = subprocess.check_output(["git", "-C", LCPP, "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            c = "unknown"
        (ld / "llama_cpp_commit.txt").write_text(c + "\n"); g.update(F16=f16.name, llama_cpp_commit=c); r["gguf"] = g
    r["sec"] = round(time.time() - t0)
    rep.setdefault("llms", {})[det] = r; save(); L.log(f"{det}: {json.dumps(r)[:1200]}")

# ------------------------------------------------------------------ scripts + manifest
sd = OUT / "scripts"; sd.mkdir(exist_ok=True)
for f in ("14_gguf_eval.py", "quell_common.py"):
    if (Path(__file__).parent / f).exists(): shutil.copy2(Path(__file__).parent / f, sd / f)
save()
files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json")
man = dict(bundle=str(OUT), created=time.strftime("%Y-%m-%d %H:%M:%S"), n_files=len(files),
           files=[dict(path=str(p.relative_to(OUT)), bytes=p.stat().st_size, sha256=L.sha256_file(p)) for p in files])
L.dump(man, OUT / "manifest.json")
L.log(f"manifest: {len(files)} files, {sum(f['bytes'] for f in man['files']) / 1e9:.2f} GB -> {OUT / 'manifest.json'} | DONE")
