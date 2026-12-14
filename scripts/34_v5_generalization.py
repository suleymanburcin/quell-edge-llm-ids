#!/usr/bin/env python3
"""QUELL v5 step 34 (GPU for LLM/encoder folds; RF/XGB/MLP folds are CPU) — unknown-attack generalization.

Leave-one-attack-out under the SHARED v5 protocol (reviewer R3.3: the only v5 experiment that retrains):
  * folds: Edge-IIoTset one fold per attack class; CICIoT2023 and N-BaIoT one fold per attack family
    (QUELL_HOLDOUT=class|family overrides). Family maps as in v4 (15_generalization.py).
  * training rows: the seed-42 v5 training subset (splits/v5/<ds>_subsets.npz, <=2,000/class, TRAIN_CAP)
    MINUS every row of the held-out class(es); no re-sampling, so the remaining classes keep exactly the rows the
    main detectors were trained on. EPOCHS=2, identical hyperparameters (RF/XGB/MLP as 31, QLoRA/ModernBERT as 32),
    identical max-length rule (q.maxlen_rule on the full training pool, i.e. the same L as the main run).
  * evaluation rows (from the fixed v5 evaluation subset, each capped at 5,000, seed 0):
      H   = held-out attack rows, BEN = benign rows, KNOWN = rows of the attacks that were trained on.
  * metrics per detector and fold (score s = 1 - P(benign)):
      argmax decision : unseen_recall (H called "attack"), benign_fpr, known_recall
      AUROC (BEN vs H), and AUROC (BEN vs KNOWN) for reference
      recall of H at a fixed benign FPR of 1 % and 5 %:
        - roc_point  : threshold = (1-FPR) quantile of the BEN scores (operating point read off the ROC curve)
        - val_thresh : threshold from benign rows of the VALIDATION partition (<=2,000, seed 0) — a threshold that
                       could be set in deployment; the achieved test FPR is reported next to the recall.
Resumable at (fold, detector) granularity: results/v5/generalization/<ds>/<fold>__<det>.json; the merged file
results/v5/generalization_<ds>.json is rebuilt at the end of every run (and by --merge). Two processes may work on
the same dataset if they get disjoint QUELL_FOLDS and/or QUELL_DETS.

ENV: QUELL_DATASET (edge_iiotset), QUELL_DETS (rf,xgb,mlp,modernbert,qwen15), QUELL_SEED (42),
     QUELL_FOLDS (all | comma list of fold names and/or index ranges such as 0-6,9), QUELL_HOLDOUT, QUELL_GPU,
     QUELL_CAP (5000), OMP_NUM_THREADS (default 1), QUELL_KEEP_CKPT=1 (keep fold checkpoints)
Usage:  python scripts/34_v5_generalization.py [--dry-run | --status | --merge]
"""
import os, sys, re, json, time, gc, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np, pandas as pd
import quell_v5 as q

DS = os.environ.get("QUELL_DATASET", "edge_iiotset")
DETS = L.env_list("QUELL_DETS", "rf,xgb,mlp,modernbert,qwen15")
SEED = int(os.environ.get("QUELL_SEED", "42"))
HOLDOUT = os.environ.get("QUELL_HOLDOUT", "class" if DS == "edge_iiotset" else "family")
CAP = int(os.environ.get("QUELL_CAP", "5000")); VAL_CAP = 2000
FPRS = [0.01, 0.05]
OUTD = q.resdir() / "generalization" / DS
OUT = q.resdir() / f"generalization_{DS}.json"

CICIOT_FAMILIES = {   # CICIoT2023 taxonomy (Neto et al., 2023) — as in 15_generalization.py
    "DDoS": lambda c: c.startswith("DDoS-"),
    "DoS": lambda c: c.startswith("DoS-"),
    "Mirai": lambda c: c.startswith("Mirai-"),
    "Recon": lambda c: c.startswith("Recon-") or c == "VulnerabilityScan",
    "Spoofing": lambda c: c in ("DNS_Spoofing", "MITM-ArpSpoofing"),
    "Web": lambda c: c in ("Backdoor_Malware", "BrowserHijacking", "CommandInjection", "SqlInjection",
                           "Uploading_Attack", "XSS"),
    "BruteForce": lambda c: c == "DictionaryBruteForce",
}
NBAIOT_FAMILIES = {"gafgyt": lambda c: c.startswith("gafgyt"), "mirai": lambda c: c.startswith("mirai")}


def fold_definitions(classes, benign):
    attacks = [c for c in classes if c != benign]
    if HOLDOUT == "family":
        fam = CICIOT_FAMILIES if DS == "ciciot2023" else NBAIOT_FAMILIES
        fd = {f: [c for c in attacks if fn(c)] for f, fn in fam.items()}
        fd = {f: v for f, v in fd.items() if v}
        miss = set(attacks) - {c for v in fd.values() for c in v}
        assert not miss, f"family mapping misses classes: {miss}"
        return fd
    return {c: [c] for c in attacks}


def select_folds(names):
    spec = os.environ.get("QUELL_FOLDS", "").strip()
    if not spec or spec == "all": return names
    keep = []
    for tok in spec.split(","):
        tok = tok.strip()
        if re.fullmatch(r"\d+-\d+", tok):
            a, b = map(int, tok.split("-")); keep += names[a:b + 1]
        elif re.fullmatch(r"\d+", tok):
            keep.append(names[int(tok)])
        elif tok in names:
            keep.append(tok)
        else:
            raise SystemExit(f"QUELL_FOLDS: unknown fold '{tok}'. Folds: {list(enumerate(names))}")
    return [n for n in names if n in set(keep)]


def safe(s): return re.sub(r"[^A-Za-z0-9_.-]", "_", s)
def fold_file(F, det): return OUTD / f"{safe(F)}__{det}.json"


def val_benign_rows(y, benign):
    p = q.v5dir() / "nbaiot_split_v5.npz" if DS == "nbaiot" else q.root() / "splits" / f"{DS}_split.npz"
    try:
        z = np.load(p)
        if "val" not in z.files: return np.array([], int)
        v = z["val"]; v = v[y[v] == benign]
        if len(v) > VAL_CAP: v = np.sort(np.random.default_rng(q.SUBSET_SEED).choice(v, VAL_CAP, replace=False))
        return v
    except FileNotFoundError:
        return np.array([], int)


def eval_rows(ev, y, H, benign):
    r = np.random.default_rng(q.SUBSET_SEED)
    def cap(a): return np.sort(r.choice(a, CAP, replace=False)) if len(a) > CAP else a
    h = cap(ev[np.isin(y[ev], H)])
    ben = cap(ev[y[ev] == benign])
    oth = cap(ev[(~np.isin(y[ev], H)) & (y[ev] != benign)])
    return h, ben, oth


def fold_metrics(P, classes_model, rows, y, benign, vb_scores=None):
    from sklearn.metrics import roc_auc_score
    cm = list(classes_model); bi = cm.index(benign)
    pred = {k: np.asarray(cm)[P[k].argmax(1)] for k in P}
    s = {k: 1.0 - P[k][:, bi] for k in P}
    det = lambda k: float(np.mean(pred[k] != benign)) if len(pred[k]) else float("nan")
    out = dict(unseen_recall=round(det("H"), 4), benign_fpr=round(det("ben"), 4), known_recall=round(det("oth"), 4),
               n_unseen=int(len(s["H"])), n_benign=int(len(s["ben"])), n_known=int(len(s["oth"])))
    def auroc(a, b):
        if len(a) == 0 or len(b) == 0: return None
        yy = np.r_[np.zeros(len(a)), np.ones(len(b))]
        return round(float(roc_auc_score(yy, np.r_[a, b])), 4)
    out["auroc_unseen"] = auroc(s["ben"], s["H"]); out["auroc_known"] = auroc(s["ben"], s["oth"])
    rp = {}
    for f in FPRS:
        thr = float(np.quantile(s["ben"], 1 - f, method="higher"))
        rp[str(f)] = dict(threshold=thr, unseen_recall=round(float(np.mean(s["H"] > thr)), 4),
                          known_recall=round(float(np.mean(s["oth"] > thr)), 4),
                          achieved_benign_fpr=round(float(np.mean(s["ben"] > thr)), 4))
    out["recall_at_fpr_roc_point"] = rp
    if vb_scores is not None and len(vb_scores):
        rv = {}
        for f in FPRS:
            thr = float(np.quantile(vb_scores, 1 - f, method="higher"))
            rv[str(f)] = dict(threshold=thr, unseen_recall=round(float(np.mean(s["H"] > thr)), 4),
                              known_recall=round(float(np.mean(s["oth"] > thr)), 4),
                              test_benign_fpr=round(float(np.mean(s["ben"] > thr)), 4),
                              val_benign_fpr=round(float(np.mean(vb_scores > thr)), 4), n_val_benign=int(len(vb_scores)))
        out["recall_at_fpr_val_threshold"] = rv
    return out


def merge(folds_def):
    res = {"dataset": DS, "seed": SEED, "holdout": HOLDOUT, "benign": q.BENIGN[DS],
           "protocol": dict(train_rows=f"splits/v5 train_s{SEED} minus held-out class rows (TRAIN_CAP={q.TRAIN_CAP}/class)",
                            epochs=q.EPOCHS, eval_rows=f"fixed v5 eval subset; H/benign/known each capped at {CAP} (seed {q.SUBSET_SEED})",
                            score="1 - P(benign)", fpr_targets=FPRS,
                            max_len_rule="q.maxlen_rule on the full training pool (same L as the main run)",
                            hyperparameters="RF/XGB/MLP as 31_v5_classic.py (n_jobs=1); QLoRA / ModernBERT as 32_v5_detect.py"),
           "fold_members": folds_def, "folds": {}}
    for F in folds_def:
        for p in sorted(OUTD.glob(f"{safe(F)}__*.json")):
            d = L.load_json(p, None)
            if d: res["folds"].setdefault(F, {})[p.stem.split("__", 1)[1]] = d
    summ = {}
    dets = sorted({d for v in res["folds"].values() for d in v})
    for d in dets:
        rows = [v[d] for v in res["folds"].values() if d in v]
        def agg(get):
            x = [get(r) for r in rows]; x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
            return dict(mean=round(float(np.mean(x)), 4), min=round(float(np.min(x)), 4), n=len(x)) if x else None
        summ[d] = dict(n_folds=len(rows), unseen_recall=agg(lambda r: r["unseen_recall"]),
                       benign_fpr=agg(lambda r: r["benign_fpr"]), known_recall=agg(lambda r: r["known_recall"]),
                       auroc_unseen=agg(lambda r: r["auroc_unseen"]),
                       **{f"unseen_recall_at_fpr{f}_roc": agg(lambda r, f=f: r["recall_at_fpr_roc_point"][str(f)]["unseen_recall"]) for f in FPRS},
                       **{f"unseen_recall_at_fpr{f}_val": agg(lambda r, f=f: r.get("recall_at_fpr_val_threshold", {}).get(str(f), {}).get("unseen_recall")) for f in FPRS})
    res["summary"] = summ; res["complete"] = {d: summ[d]["n_folds"] == len(folds_def) for d in summ}
    L.dump(res, OUT)
    return res


# ------------------------------------------------------------------ main
OUTD.mkdir(parents=True, exist_ok=True)
df = q.load_df(DS); feats, label = q.features(DS, df, "v5"); sub = q.subsets(DS)
y = np.asarray(df[label].astype(str).to_numpy(), dtype=str); classes_all = sorted(np.unique(y).tolist()); benign = q.BENIGN[DS]
assert benign in classes_all, f"benign class {benign} not in data"
folds_def = fold_definitions(classes_all, benign)
names = list(folds_def); todo = select_folds(names)
tr = sub[f"train_s{SEED}"]; ev = sub["eval"]; tr_pool, _ = q.split(DS)
vb = val_benign_rows(y, benign)

if "--merge" in sys.argv or "--status" in sys.argv:
    r = merge(folds_def)
    for F in names:
        print(f"{F:28s}", {d: r['folds'].get(F, {}).get(d, {}).get('unseen_recall', '-') for d in DETS})
    print("summary:", json.dumps(r["summary"], indent=1)[:4000]); sys.exit(0)

plan = []
for fi, F in enumerate(names):
    H = folds_def[F]; sel = tr[~np.isin(y[tr], H)]; h, ben, oth = eval_rows(ev, y, H, benign)
    steps = int(np.ceil(np.ceil(len(sel) / 2) / 8)) * q.EPOCHS     # bs 2 x GA 8 (QLoRA) == bs 8 x GA 2 (ModernBERT)
    pending = [d for d in DETS if not fold_file(F, d).exists()]
    plan.append(dict(i=fi, fold=F, members=H, n_train=int(len(sel)), K=int(len(np.unique(y[sel]))), n_unseen=int(len(h)),
                     n_benign=int(len(ben)), n_known=int(len(oth)), opt_steps=steps, selected=F in todo, pending=pending))
L.log(f"{DS}: {len(feats)} features | holdout={HOLDOUT} | {len(names)} folds, selected {len(todo)} | dets={DETS} | "
      f"train_s{SEED}={len(tr):,} eval={len(ev):,} val-benign={len(vb):,}")
for p in plan:
    print(f"  [{p['i']:2d}] {'*' if p['selected'] else ' '} {p['fold']:26s} train={p['n_train']:6,} K={p['K']:2d} H={p['n_unseen']:5,} "
          f"ben={p['n_benign']:5,} known={p['n_known']:5,} steps/LLM-run={p['opt_steps']:5,} pending={p['pending']}", flush=True)
if "--dry-run" in sys.argv:
    llm = [d for d in DETS if L.is_llm(d)]
    tot = sum(p["opt_steps"] for p in plan if p["selected"] and any(d in p["pending"] for d in llm))
    print(f"DRY RUN: {tot:,} optimizer steps per LLM detector over the selected pending folds "
          f"(Qwen2.5-1.5B Edge-IIoTset reference: 1.55 s/step -> {tot * 1.55 / 3600:.1f} h)")
    sys.exit(0)

need_llm = any(L.is_llm(d) for d in DETS)
if need_llm: L.select_gpu()
from sklearn.preprocessing import LabelEncoder
X = q.numeric_matrix(df, feats) if any(d in L.CLASSIC for d in DETS) else None
texts = None
for F in todo:
    H = folds_def[F]; sel = tr[~np.isin(y[tr], H)]; h, ben, oth = eval_rows(ev, y, H, benign)
    if len(h) == 0: L.log(f"{F}: no held-out rows in the evaluation subset -> skipped"); continue
    le = LabelEncoder().fit(y[sel]); K = len(le.classes_); rows = {"H": h, "ben": ben, "oth": oth}
    for det in DETS:
        fp = fold_file(F, det)
        if fp.exists(): L.log(f"{F}/{det} done, skip"); continue
        q.set_all_seeds(SEED); t0 = time.time()
        L.log(f"== fold {F} ({len(H)} class(es)) | {det} | train={len(sel):,} K={K} | H={len(h):,} ben={len(ben):,} known={len(oth):,}")
        if det in L.CLASSIC:
            m = L.make_classic(det, SEED, K).fit(X[sel], le.transform(y[sel]))
            P = {k: m.predict_proba(X[v]) for k, v in rows.items()}
            vbs = 1.0 - m.predict_proba(X[vb])[:, list(le.classes_).index(benign)] if len(vb) else None
            extra = {}
        else:
            torch = L.torch_setup()
            mid = L.LLM_MODELS[det]
            from transformers import AutoTokenizer
            if texts is None:
                need = np.unique(np.concatenate([tr, ev, vb]))
                r2t = q.row_to_text_fn(feats, "full")
                L.log(f"serializing {len(need):,} records")
                texts = np.empty(len(df), dtype=object); texts[need] = df.iloc[need].apply(r2t, axis=1).values
                samp = np.random.default_rng(q.SUBSET_SEED).choice(tr_pool, min(3000, len(tr_pool)), replace=False)
                miss = samp[[texts[j] is None for j in samp]]
                if len(miss): texts[miss] = df.iloc[miss].apply(r2t, axis=1).values
            tok0 = AutoTokenizer.from_pretrained(mid)
            if tok0.pad_token is None: tok0.pad_token = tok0.eos_token
            ML, lstat = q.maxlen_rule(tok0, texts, tr_pool)
            mm = L.llm_dir(DS, det, SEED) / "quell_meta.json"
            main_ml = json.load(open(mm))["max_len"] if mm.exists() else None
            if main_ml is not None and main_ml != ML: L.log(f"WARNING: max_len {ML} differs from the main run ({main_ml})")
            ckpt = q.root() / "models" / "v5" / "ckpt" / f"gen_{DS}_{safe(F)}_{L.model_tag(det)}_s{SEED}"
            torch.cuda.reset_peak_memory_stats()
            model, tok, info = L.train_seqcls(mid, texts, y, sel, le, ML, SEED, ckpt)
            L.log(f"   trained {info['train_s']}s")
            P = {k: L.seqcls_proba(model, tok, texts[v], ML) for k, v in rows.items()}
            vbs = (1.0 - L.seqcls_proba(model, tok, texts[vb], ML)[:, list(le.classes_).index(benign)]) if len(vb) else None
            extra = dict(model=mid, max_len=ML, max_len_main_run=main_ml, len_stats=lstat, **info,
                         peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            del model; gc.collect(); torch.cuda.empty_cache()
            if os.environ.get("QUELL_KEEP_CKPT") != "1": shutil.rmtree(ckpt, ignore_errors=True)
        r = fold_metrics(P, le.classes_, rows, y, benign, vbs)
        r.update(fold=F, members=H, det=det, n_train=int(len(sel)), K=K, seed=SEED, sec=round(time.time() - t0), **extra)
        L.dump(r, fp)
        L.log(f"   {det}: unseen_recall={r['unseen_recall']} fpr={r['benign_fpr']} known={r['known_recall']} "
              f"AUROC={r['auroc_unseen']} R@1%={r['recall_at_fpr_roc_point']['0.01']['unseen_recall']} "
              f"R@5%={r['recall_at_fpr_roc_point']['0.05']['unseen_recall']}")
    merge(folds_def)
res = merge(folds_def)
L.log(f"SUMMARY {json.dumps(res['summary'])[:1500]}\n-> {OUT} | DONE")
