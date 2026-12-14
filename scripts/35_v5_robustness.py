#!/usr/bin/env python3
"""QUELL v5 step 35 (GPU for ModernBERT/LLM inference) — noise robustness and query-based evasion (Eq. 7)
on the SAVED v5 detectors (reviewer R3.3: no retraining; RF/XGB/MLP from 31, ModernBERT/Qwen from 32).

Perturbation model (numeric features only; categorical fields unchanged):
  sigma_j = std of numeric feature j over the TRAINING rows of this seed (splits/v5 train_s<seed>);
  training range [lo_j, hi_j] and "integer-valued" (all training values integral) from the same rows.
(1) Noise sweep, Gaussian x' = x + eps*sigma*N(0,1), eps in {0, 0.1, 0.25, 0.5, 1.0}, on a FIXED row set
    (default: the stratified on-device subset; QUELL_NOISE_ROWS=eval8000 -> stratified 8,000 from the evaluation
    subset, seed 0). The noise draw for each eps is fixed (rng 100+1000*eps), so every detector sees identical rows
    and identical perturbations. Two variants:
      (a) unconstrained     : perturbed values used as-is (LLM text: written as floats, template rounding to 4 d.p.)
      (b) format-controlled : values projected to the training range (widened to contain the record's own clean
                              value), integer-valued features rounded, and serialized with the identical formatter as
                              clean data (integer-typed columns stay integers) -> isolates feature perturbation from
                              serialization/format shift.
    Reported: macro-F1 over all classes (+ accuracy) per eps; eps=0 is the clean subset (both variants identical)
    and is checked against the predictions saved by 31/32 (agreement fraction).
(2) Black-box evasion, Eq. (7) as corrected after the audit: N=20 independent tries with uniform noise
    x' = x + eps*sigma*U(-1,1), eps=0.3, on 800 attack records of the evaluation subset (fixed, seed 2). Attack
    records that the detector ALREADY predicts benign before perturbation are EXCLUDED; evasion rate = fraction of
    the remaining records for which at least one try is predicted benign (Wilson 95% CI). Both variants (a)/(b).
Output: results/v5/robustness_<ds>_s<seed>.json (resumable per detector and block)
ENV: QUELL_DATASET (edge_iiotset), QUELL_SEED (42), QUELL_DETS (rf,xgb,mlp,modernbert,qwen15), QUELL_GPU,
     QUELL_NOISE_ROWS (device|eval8000), QUELL_EVASION_N (800), QUELL_EVASION_TRIES (20), QUELL_EVASION_EPS (0.3),
     QUELL_VARIANTS (unconstrained,format), QUELL_BS (LLM batch), OMP_NUM_THREADS
Usage:  python scripts/35_v5_robustness.py [--dry-run | --status]
"""
import os, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np
import quell_v5 as q

DS = os.environ.get("QUELL_DATASET", "edge_iiotset")
SEED = int(os.environ.get("QUELL_SEED", "42"))
DETS = L.env_list("QUELL_DETS", "rf,xgb,mlp,modernbert,qwen15")
# "qwen15@fp16" / "qwen15@int8": the seed-SEED Qwen2.5-1.5B detector in the workstation formats of Table IV (adapter merged
# into the de-quantized NF4 base, plain FP16; the same merged model under bitsandbytes LLM.int8()); "qwen15" = trained NF4 form
NOISE_ROWS = os.environ.get("QUELL_NOISE_ROWS", "device")
EPS_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
EV_N = int(os.environ.get("QUELL_EVASION_N", "800"))
EV_TRIES = int(os.environ.get("QUELL_EVASION_TRIES", "20"))
EV_EPS = float(os.environ.get("QUELL_EVASION_EPS", "0.3"))
VARIANTS = L.env_list("QUELL_VARIANTS", "unconstrained,format")
OUT = q.resdir() / f"robustness_{DS}_s{SEED}.json"

if "--status" in sys.argv:
    r = L.load_json(OUT, {})
    for d, v in r.get("detectors", {}).items():
        print(d, {k: (v[k].get("macro_f1") if isinstance(v[k], dict) and "macro_f1" in v[k] else
                      v[k].get("evasion_rate") if isinstance(v[k], dict) else v[k]) for k in v})
    sys.exit(0)

df = q.load_df(DS); feats, label = q.features(DS, df, "v5"); sub = q.subsets(DS)
y = np.asarray(df[label].astype(str).to_numpy(), dtype=str); classes_all = sorted(np.unique(y).tolist()); benign = q.BENIGN[DS]
tr = sub[f"train_s{SEED}"]; ev = sub["eval"]
PT = L.Perturb(df, feats, tr, "full")
if NOISE_ROWS == "device":
    nrows = sub["device"]
else:
    nrows = L.stratified(ev, y, 8000, q.SUBSET_SEED)
att_pool = ev[y[ev] != benign]
att = np.sort(np.random.default_rng(q.SUBSET_SEED + 2).choice(att_pool, min(EV_N, len(att_pool)), replace=False))
avail = {d: L.detector_available(DS, d.split("@")[0], SEED) for d in DETS}
L.log(f"{DS} s{SEED}: {len(feats)} features ({len(PT.num)} numeric perturbed) | noise rows={len(nrows):,} ({NOISE_ROWS}) | "
      f"evasion: {len(att)} attack records x {EV_TRIES} tries @ eps={EV_EPS} | variants={VARIANTS}")
L.log(f"detectors available: {avail}")
n_inf = len(nrows) * (1 + 2 * (len(EPS_GRID) - 1)) + len(att) * (1 + EV_TRIES * len(VARIANTS))
L.log(f"inferences per detector: {n_inf:,}")
if "--dry-run" in sys.argv:
    print("zero-sigma numeric features (unperturbable):", [c for c, s in zip(PT.num, PT.sigma) if s == 0])
    print("integer-valued numeric features:", int(PT.isint.sum()), "/", len(PT.num))
    ok = PT.check_clean(nrows[:50]); print("serializer reproduces clean text:", ok)
    sys.exit(0 if ok else 1)
assert PT.check_clean(nrows[:200]), "serializer differs from the training formatter"

res = L.load_json(OUT, {})
res.update(dataset=DS, seed=SEED, benign=benign, n_features=len(feats), numeric_features=PT.num,
           noise_spec=dict(kind="gaussian", formula="x + eps*sigma*N(0,1)", eps_grid=EPS_GRID,
                           rows=f"{NOISE_ROWS} ({len(nrows)} records, fixed, seed-independent)", rng="default_rng(100+int(1000*eps))",
                           sigma=f"std of each numeric feature over train_s{SEED} ({len(tr)} rows)",
                           variants={"unconstrained": "perturbed values serialized as-is (floats, template rounding)",
                                     "format": "clip to training range widened to the record's clean value, integer-valued "
                                               "features rounded, identical formatter as clean data"}),
           evasion_spec=dict(equation="Eq. 7 (audit-corrected)", noise="uniform", formula="x + eps*sigma*U(-1,1)", eps=EV_EPS,
                             tries=EV_TRIES, n_attack_records=int(len(att)), rows="attack records of the v5 eval subset, rng seed 2",
                             rng="default_rng(500+t) per try t", exclusion="records predicted benign before perturbation are excluded",
                             rate="evaded / (n_attack_records - n_excluded); evaded = >=1 try predicted benign"))
res.setdefault("detectors", {})
save = lambda: L.dump(res, OUT)

# fixed perturbations (identical for every detector)
NOISE = {eps: PT.noise(nrows, eps, np.random.default_rng(100 + int(1000 * eps)), "gaussian") for eps in EPS_GRID if eps > 0}
EVN = [PT.noise(att, EV_EPS, np.random.default_rng(500 + t), "uniform") for t in range(EV_TRIES)]
X = q.numeric_matrix(df, feats)


def inputs(kind, rows, V, j, variant):
    """returns the classical matrix or the list of texts for the perturbed rows"""
    if variant == "format": V = PT.project(rows, V.copy(), j)
    if kind == "classic": return PT.X(X[rows], V, j)
    return PT.texts(rows, V, j, mode="format" if variant == "format" else "raw")


class PrecDet:
    """Qwen2.5-1.5B detector of Table III in a workstation format (Table IV): fp16 = adapter merged into the de-quantized
    NF4 base (qlora_merge.dequantized_merge), plain FP16 inference; int8 = that merged model loaded with LLM.int8()."""
    def __init__(self, base_det, prec):
        import json as _json, shutil as _sh
        torch = L.torch_setup()
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
        from qlora_merge import dequantized_merge
        d = L.llm_dir(DS, base_det, SEED); meta = _json.load(open(d / "quell_meta.json"))
        self.classes = np.asarray(meta["classes"]).astype(str); self.max_len = int(meta["max_len"]); self.ser = meta.get("ser", "full")
        tok = AutoTokenizer.from_pretrained(str(d))
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        m = dequantized_merge(meta["base_model"], len(self.classes), tok.pad_token_id, d)
        if prec == "int8":
            tmp = q.root() / "models" / "v5" / "quant_tmp" / f"{DS}_{base_det}_s{SEED}_merged_rob"
            m.save_pretrained(str(tmp)); del m; torch.cuda.empty_cache()
            m = AutoModelForSequenceClassification.from_pretrained(str(tmp), device_map={"": 0},
                                                                   quantization_config=BitsAndBytesConfig(load_in_8bit=True))
            _sh.rmtree(tmp, ignore_errors=True)
        elif prec != "fp16":
            raise SystemExit(f"unknown precision {prec}")
        m.config.pad_token_id = tok.pad_token_id
        self.model, self.tok, self.torch = m.eval(), tok, torch
        self.dev = next(m.parameters()).device; self.bs = int(os.environ.get("QUELL_BS", "16"))

    def proba(self, texts):
        torch = self.torch; texts = list(texts)
        if not texts: return np.zeros((0, len(self.classes)), np.float32)
        order = np.argsort([len(t) for t in texts]); out = []
        for s0 in range(0, len(texts), self.bs):
            js = order[s0:s0 + self.bs]
            enc = self.tok([texts[k] for k in js], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out.append(torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
        P = np.concatenate(out); R = np.empty_like(P); R[order] = P
        return R

    def close(self):
        del self.model; self.torch.cuda.empty_cache()


def run(det):
    D = res["detectors"].setdefault(det, {})
    base, prec = (det.split("@") + [None])[:2]
    if prec:
        m = PrecDet(base, prec); kind = "llm"
        pred = lambda inp: m.classes[m.proba(inp).argmax(1)]
        clean_in = lambda rows: [t for t in df.iloc[rows].apply(PT.r2t, axis=1)]
    elif L.is_llm(det):
        m = L.LLMDet(DS, det, SEED); kind = "llm"
        if m.ser != "full": raise SystemExit(f"{det}: robustness is defined for the full serialization, model has {m.ser}")
        pred = lambda inp: m.classes[m.proba(inp).argmax(1)]
        clean_in = lambda rows: [t for t in df.iloc[rows].apply(PT.r2t, axis=1)]
    else:
        m = L.ClassicDet(DS, det, SEED); kind = "classic"
        pred = m.predict
        clean_in = lambda rows: X[rows]
    t0 = time.time()
    # (1) noise sweep
    if "noise_format" not in D or "noise_unconstrained" not in D:
        p0 = pred(clean_in(nrows))
        f0 = L.macro_f1(y[nrows], p0, classes_all); a0 = round(float(np.mean(p0 == y[nrows])), 4)
        sanity = None
        pp = L.pred_path(DS, base, SEED)
        if NOISE_ROWS == "device" and pp.exists():
            z = np.load(pp, allow_pickle=True)
            if np.array_equal(z["device_idx"], nrows):
                saved = np.asarray(z["classes"]).astype(str)[z["device_proba"].argmax(1)]
                sanity = round(float(np.mean(saved == p0)), 4)
        D["clean_agreement_with_saved_preds"] = sanity
        for variant in ("unconstrained", "format"):
            key = f"noise_{variant}"
            if key in D: continue
            f1s, accs = [f0], [a0]
            for eps in EPS_GRID[1:]:
                V, j = NOISE[eps]; p = pred(inputs(kind, nrows, V, j, variant))
                f1s.append(L.macro_f1(y[nrows], p, classes_all)); accs.append(round(float(np.mean(p == y[nrows])), 4))
            D[key] = dict(eps=EPS_GRID, macro_f1=f1s, acc=accs); save()
            L.log(f"  {det} noise[{variant}] macroF1={f1s}")
    # (2) evasion (Eq. 7)
    p_clean = pred(clean_in(att)); excl = p_clean == benign; keep = ~excl
    for variant in VARIANTS:
        key = f"evasion_{variant}"
        if key in D: continue
        succ = np.zeros(len(att), bool); first = np.full(len(att), -1)
        for t, (V, j) in enumerate(EVN):
            p = pred(inputs(kind, att, V, j, variant)) == benign
            first[(first < 0) & p & keep] = t; succ |= p
        k = int(np.sum(succ & keep)); n = int(keep.sum())
        D[key] = dict(n_attack_records=int(len(att)), n_excluded_clean_benign=int(excl.sum()), n_evaluated=n, n_evaded=k,
                      evasion_rate=round(k / n, 4) if n else None, wilson95=L.wilson(k, n),
                      mean_tries_to_evade=round(float(np.mean(first[first >= 0] + 1)), 2) if k else None,
                      v4_definition_rate_incl_already_benign=round(float(np.mean(succ | excl)), 4))
        save(); L.log(f"  {det} evasion[{variant}] {D[key]}")
    D["sec"] = round(time.time() - t0 + D.get("sec", 0)); save()
    if kind == "llm": m.close()


for det in DETS:
    D = res["detectors"].get(det, {})
    if all(k in D for k in ("noise_unconstrained", "noise_format")) and all(f"evasion_{v}" in D for v in VARIANTS):
        L.log(f"{det} done, skip"); continue
    if not avail[det]: L.log(f"{det}: saved model not found -> skipped (run 31/32 first)"); continue
    if L.is_llm(det.split("@")[0]) and "CUDA_VISIBLE_DEVICES" not in os.environ: L.select_gpu()
    L.log(f"== {det}"); run(det)
L.log(f"-> {OUT} | DONE")
