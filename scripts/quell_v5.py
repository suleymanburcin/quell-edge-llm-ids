"""QUELL v5 (revision 2) — single shared protocol for every experiment.

One definition of: feature set, train subsets (per seed), evaluation subset (fixed, seed-independent),
on-device subset, sequence-length rule, seeding, and the feature-to-text template.
Every v5 script imports this module, so all detectors are trained and scored on identical rows.

Feature set "v5" (Edge-IIoTset): the v4 identifier-free set minus the raw TCP sequence/ack/checksum
fields (tcp.ack_raw, tcp.seq, tcp.ack, tcp.checksum) — reviewer R4.1.
"""
import hashlib, json, os, random
from pathlib import Path
import numpy as np, pandas as pd

LABELISH = {"label", "attack", "attack_type", "attack_label", "type", "class",
            "category", "marker", "__label__"}
SEEDS = [42, 1, 2, 3, 4]
TRAIN_CAP = 2000          # records per class in the training subset
EPOCHS = 2
EVAL_CAP = 60000          # CICIoT2023 / N-BaIoT evaluation subset size (Edge-IIoTset: full test partition)
DEVICE_N = 3000           # stratified on-device subset
MAXLEN_CAP = 2048
SUBSET_SEED = 0           # evaluation / device subsets and length sample do NOT depend on the training seed
NOID_DROP = ["tcp.srcport", "tcp.dstport", "udp.port", "tcp.options", "tcp.payload", "http.file_data",
             "http.request.full_uri", "http.request.uri.query", "icmp.transmit_timestamp", "mqtt.msg",
             "udp.stream", "tcp.stream"]
STRICT_DROP = ["tcp.ack_raw", "tcp.seq", "tcp.ack", "tcp.checksum"]
DATASETS = ["edge_iiotset", "ciciot2023", "nbaiot"]


def root():
    return Path(os.environ.get("QUELL_ROOT", Path.home() / "quell-edge-llm-ids"))


def v5dir():
    d = root() / "splits" / "v5"; d.mkdir(parents=True, exist_ok=True); return d


def resdir():
    d = root() / "results" / "v5"; d.mkdir(parents=True, exist_ok=True); return d


def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        from transformers import set_seed
        set_seed(seed)
    except ImportError:
        pass


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def meta(dataset):
    return json.load(open(root() / "results" / "split_report.json"))[dataset]


def load_df(dataset):
    return pd.read_parquet(root() / "data" / "processed" / f"{dataset}.parquet").reset_index(drop=True)


def features(dataset, df, featset="v5"):
    m = meta(dataset); label = m["label_col"]
    drop = {label} | set(m.get("leaky_candidates", []))
    for k in ("group_col", "time_col"):
        if m.get(k): drop.add(m[k])
    drop |= {c for c in df.columns if c != label and c.lower() in LABELISH}
    base = [c for c in df.columns if c not in drop]
    if dataset == "edge_iiotset":
        if featset in ("noid", "v5"): base = [c for c in base if c not in NOID_DROP]
        if featset == "v5": base = [c for c in base if c not in STRICT_DROP]
    return base, label


def split(dataset):
    """train/val/test indices: v4 splits for Edge-IIoTset and CICIoT2023; v5 split for N-BaIoT."""
    p = v5dir() / f"{dataset}_split_v5.npz"
    if dataset == "nbaiot":
        if not p.exists(): raise FileNotFoundError(f"{p} missing — run 30_v5_prepare.py first")
        s = np.load(p)
    else:
        s = np.load(root() / "splits" / f"{dataset}_split.npz")
    return s["train"], s["test"]


def row_to_text_fn(feats, style="full"):
    """style=full: the paper's template (4 decimals). style=compact: R3.2 cost experiment
    (field index instead of name, 2 significant decimals) — see 36_v5_compact.py."""
    if style == "full":
        def f(r):
            parts = []
            for c in feats:
                v = r[c]
                if isinstance(v, (float, np.floating)): v = round(float(v), 4)
                parts.append(f"{c}={v}")
            return "Network traffic flow. " + ", ".join(parts) + " . Attack type:"
    else:
        def f(r):
            parts = []
            for i, c in enumerate(feats):
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    v = float(v); v = int(v) if v.is_integer() else float(f"{v:.3g}")
                parts.append(f"f{i}={v}")
            return " ".join(parts) + " ->"
    return f


def subsets(dataset):
    """Fixed subsets saved by 30_v5_prepare.py: train_s{seed}, eval, device."""
    z = np.load(v5dir() / f"{dataset}_subsets.npz")
    return {k: z[k] for k in z.files}


def numeric_matrix(df, feats):
    """Classical-detector input: categorical columns factorized over the whole table (label-free),
    float32 (the same array is exported to ONNX / the Jetson — no clipping)."""
    from pandas.api.types import is_numeric_dtype
    X = df[feats].copy()
    for c in X.columns:
        if not is_numeric_dtype(X[c]): X[c] = pd.factorize(X[c])[0]
    X = X.astype("float64").values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X.astype("float32")


def maxlen_rule(tok, texts, train_pool, n=3000):
    """ONE rule for all LLM/encoder runs: p99 of tokenized length over 3,000 records drawn (seed 0)
    from the training pool, +16, capped at 2,048. Seed-independent, so every seed uses the same L."""
    rng = np.random.default_rng(SUBSET_SEED)
    s = rng.choice(train_pool, min(n, len(train_pool)), replace=False)
    L = np.array([len(tok(texts[j])["input_ids"]) for j in s])
    ml = int(min(MAXLEN_CAP, int(np.percentile(L, 99)) + 16))
    return ml, dict(p50=float(np.percentile(L, 50)), p99=float(np.percentile(L, 99)), max=int(L.max()),
                    max_len=ml, trunc_rate=float((L > ml).mean()), n=int(len(s)))


def metrics(y_true, y_pred, classes_all, proba=None, classes_model=None, benign=None):
    from sklearn.metrics import f1_score, accuracy_score, classification_report, roc_auc_score
    present = sorted(set(y_true))
    out = dict(acc=round(float(accuracy_score(y_true, y_pred)), 4),
               macro_f1_all=round(float(f1_score(y_true, y_pred, average="macro", labels=classes_all, zero_division=0)), 4),
               macro_f1_present=round(float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)), 4),
               n=int(len(y_true)), n_classes_all=len(classes_all), n_classes_present=len(present))
    rp = classification_report(y_true, y_pred, labels=classes_all, output_dict=True, zero_division=0)
    out["per_class_f1"] = {c: round(rp[c]["f1-score"], 4) for c in classes_all}
    if proba is not None and benign is not None and classes_model is not None and benign in list(classes_model):
        bi = list(classes_model).index(benign)
        score_attack = 1.0 - proba[:, bi]; y_att = (np.asarray(y_true) != benign).astype(int)
        if 0 < y_att.sum() < len(y_att):
            out["binary_auroc"] = round(float(roc_auc_score(y_att, score_attack)), 4)
    return out


BENIGN = {"edge_iiotset": "Normal", "ciciot2023": "BenignTraffic", "nbaiot": "benign"}
