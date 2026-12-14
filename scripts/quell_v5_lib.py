"""QUELL v5 part 2 — helpers shared by scripts 34-39 (generalization, robustness, HopSkipJump, cascade,
compact serialization, export). Built on quell_v5.py; nothing here changes the protocol.

* CPU quota: the GPU host container is limited to 4 cores although nproc shows 48. Importing this module
  sets OMP/MKL/OPENBLAS thread counts to OMP_NUM_THREADS (default 1) BEFORE numpy is imported, and every
  scikit-learn / XGBoost model used here runs with n_jobs=1 (models saved by 31 with n_jobs=-1 are reset
  to 1 after loading; this does not change their predictions).
* torch, transformers, peft are imported lazily (only when an LLM/encoder is actually loaded), so every
  script can run --dry-run / --status without them.
"""
import os
NTHREADS = int(os.environ.get("OMP_NUM_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, str(NTHREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, json, time, hashlib, subprocess
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import quell_v5 as q

LLM_MODELS = {"qwen15": "Qwen/Qwen2.5-1.5B", "qwen05": "Qwen/Qwen2.5-0.5B",
              "llama1b": "unsloth/Llama-3.2-1B", "modernbert": "answerdotai/ModernBERT-base"}
CLASSIC = ("rf", "xgb", "mlp")


def log(m):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def env_list(name, default):
    return [s.strip() for s in os.environ.get(name, default).split(",") if s.strip()]


def model_tag(det):
    return LLM_MODELS[det].split("/")[-1]


def is_llm(det):
    return det in LLM_MODELS


def llm_dir(ds, det, seed, ser="full"):
    return q.root() / "models" / "v5" / "llm" / (f"{ds}_{model_tag(det)}_s{seed}" + ("" if ser == "full" else f"_{ser}"))


def classic_path(ds, det, seed, featset="v5"):
    return q.root() / "models" / "v5" / "classic" / f"{ds}_{featset}_{det}_s{seed}.joblib"


def pred_path(ds, det, seed):
    name = f"{ds}_v5_{model_tag(det)}_s{seed}" if is_llm(det) else f"{ds}_v5_{det}_s{seed}"
    return q.resdir() / "preds" / f"{name}.npz"


def detector_available(ds, det, seed):
    if is_llm(det):
        return (llm_dir(ds, det, seed) / "quell_meta.json").exists()
    return classic_path(ds, det, seed).exists()


def select_gpu():
    """identical to 32_v5_detect.py: QUELL_GPU pins the device, otherwise the GPU with most free memory"""
    if "QUELL_GPU" in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QUELL_GPU"]
    else:
        try:
            o = subprocess.check_output("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits",
                                        shell=True, text=True)
            f = [(int(x.split(",")[0]), int(x.split(",")[1])) for x in o.strip().splitlines()]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(max(f, key=lambda t: t[1])[0]); log(f"GPU free (MiB): {f}")
        except Exception as e:
            log(f"GPU selection skipped: {e}")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def torch_setup():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch


# ------------------------------------------------------------------ classical detectors
def make_classic(det, seed, K):
    """identical hyperparameters to 31_v5_classic.py, but n_jobs=1 (CPU quota)"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    if det == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=1, class_weight="balanced", random_state=seed)
    if det == "xgb":
        return xgb.XGBClassifier(n_estimators=300, max_depth=8, n_jobs=1, tree_method="hist", random_state=seed,
                                 num_class=K, objective="multi:softprob", eval_metric="mlogloss")
    if det == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                             solver="adam", batch_size=256, learning_rate_init=1e-3, max_iter=200,
                             early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=seed))
    raise ValueError(det)


def single_thread(m):
    """reset n_jobs of a loaded model to 1 (predictions unchanged)"""
    try:
        if hasattr(m, "steps"):
            for _, s in m.steps: single_thread(s)
        elif m.__class__.__name__.startswith("XGB"):
            m.set_params(n_jobs=1)
        elif hasattr(m, "n_jobs"):
            m.n_jobs = 1
    except Exception as e:
        log(f"could not set n_jobs=1 on {type(m).__name__}: {e}")
    return m


class ClassicDet:
    """model saved by 31_v5_classic.py: {"model", "classes", "feats"}; input = q.numeric_matrix (float32)"""
    def __init__(self, ds, det, seed):
        import joblib
        p = classic_path(ds, det, seed)
        d = joblib.load(p)
        self.name, self.path, self.model = det, p, single_thread(d["model"])
        self.classes = np.asarray(d["classes"]).astype(str); self.feats = list(d["feats"])

    def proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.classes[self.proba(X).argmax(1)]


# ------------------------------------------------------------------ LLM / encoder detectors
class LLMDet:
    """model saved by 32_v5_detect.py. Decoder LLMs: PEFT adapter (incl. trained score head) on the NF4 base with the
    training quantization config (= the precision the detector was trained and evaluated at in 32). ModernBERT:
    the fully fine-tuned model. Inference mirrors 32 (length-sorted batches, bf16 autocast, truncation at max_len)."""
    def __init__(self, ds, det, seed, ser="full", bs=None, path=None):
        torch = torch_setup()
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        d = Path(path) if path else llm_dir(ds, det, seed, ser)
        self.meta = json.load(open(d / "quell_meta.json"))
        self.name, self.dir = det, d
        self.classes = np.asarray(self.meta["classes"]).astype(str); self.max_len = int(self.meta["max_len"])
        self.ser = self.meta.get("ser", "full")
        tok = AutoTokenizer.from_pretrained(str(d))
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        if self.meta.get("encoder"):
            model = AutoModelForSequenceClassification.from_pretrained(str(d), torch_dtype=torch.float32).to("cuda")
            self.bs = bs or int(os.environ.get("QUELL_BS", "64"))
        else:
            from peft import PeftModel
            from qlora_merge import load_nf4_base
            base = load_nf4_base(self.meta["base_model"], len(self.classes), tok.pad_token_id)
            model = PeftModel.from_pretrained(base, str(d))
            self.bs = bs or int(os.environ.get("QUELL_BS", "16"))
        model.config.pad_token_id = tok.pad_token_id
        self.model, self.tok, self.torch = model.eval(), tok, torch
        self.dev = next(model.parameters()).device
        self.memo = {}; self.n_forward = 0

    def proba(self, texts):
        torch = self.torch
        texts = list(texts)
        if not texts: return np.zeros((0, len(self.classes)), np.float32)
        order = np.argsort([len(t) for t in texts]); out = []
        for s in range(0, len(texts), self.bs):
            js = order[s:s + self.bs]
            enc = self.tok([texts[k] for k in js], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt").to(self.dev)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
            self.n_forward += len(js)
        P = np.concatenate(out); R = np.empty_like(P); R[order] = P
        return R

    def proba_cached(self, texts):
        """one fixed output per distinct serialized input (decision-based attacks need a deterministic oracle)"""
        texts = list(texts)
        new = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if new:
            for t, p in zip(new, self.proba(new)): self.memo[t] = p
        return np.stack([self.memo[t] for t in texts]) if texts else np.zeros((0, len(self.classes)), np.float32)

    def close(self):
        import gc
        del self.model; self.memo.clear(); gc.collect(); self.torch.cuda.empty_cache()


def train_seqcls(model_id, texts, y, rows, le, ML, seed, ckpt_dir, log_every=50):
    """Training recipe copied from 32_v5_detect.py (same hyperparameters, padding, precision, schedule).
    Resumable: HF checkpoint every 200 steps in ckpt_dir. Returns the trained model (on GPU)."""
    torch = torch_setup()
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig, TrainingArguments, Trainer, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    encoder = "bert" in model_id.lower()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    K = len(le.classes_); lab = {c: i for i, c in enumerate(le.classes_)}

    class DS(torch.utils.data.Dataset):
        def __init__(s, idx): s.idx = idx
        def __len__(s): return len(s.idx)
        def __getitem__(s, i):
            j = s.idx[i]
            enc = tok(texts[j], truncation=True, max_length=ML, padding="max_length", return_tensors="pt")
            it = {k: v.squeeze(0) for k, v in enc.items()}
            it["labels"] = torch.tensor(lab[y[j]]); return it

    if encoder:
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=K, torch_dtype=torch.float32).to("cuda")
        lr, bs, ga = 5e-5, 8, 2
    else:
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=K, quantization_config=bnb, device_map={"": 0})
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
                                                 target_modules=["q_proj", "v_proj"], modules_to_save=["score"]))
        lr, bs, ga = 2e-4, 2, 8
    model.config.pad_token_id = tok.pad_token_id; model.config.use_cache = False
    args = TrainingArguments(output_dir=str(ckpt_dir), per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
                             num_train_epochs=q.EPOCHS, learning_rate=lr, bf16=BF16, fp16=not BF16,
                             gradient_checkpointing=not encoder, logging_steps=log_every, save_strategy="steps", save_steps=200,
                             save_total_limit=1, report_to=[], seed=seed, data_seed=seed,
                             dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=DS(np.asarray(rows)))
    last = get_last_checkpoint(str(ckpt_dir)) if Path(ckpt_dir).is_dir() else None
    t0 = time.time(); trainer.train(resume_from_checkpoint=last)
    return model, tok, dict(lr=lr, bs=bs, ga=ga, train_s=round(time.time() - t0), resumed_from=str(last) if last else None)


def seqcls_proba(model, tok, texts, ML, bs=8):
    """inference identical to 32_v5_detect.py proba()"""
    import torch
    model.eval(); dev = next(model.parameters()).device; texts = list(texts)
    order = np.argsort([len(t) for t in texts]); out = []
    for s in range(0, len(texts), bs):
        js = order[s:s + bs]
        enc = tok([texts[k] for k in js], truncation=True, max_length=ML, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    P = np.concatenate(out); R = np.empty_like(P); R[order] = P
    return R


# ------------------------------------------------------------------ perturbation + serialization
class Perturb:
    """Numeric-feature view of a dataset for perturbation experiments.

    V0      : float64 matrix of the NUMERIC features (q.numeric_matrix keeps them unchanged, so the classical
              input after perturbation is X with these columns replaced)
    sigma   : per-feature std on the given training rows (the seed's training subset)
    lo, hi  : per-feature min / max on the training rows; isint: all training values integral
    Text is produced by q.row_to_text_fn on a copy of the FULL dataframe rows (all columns, as 32 does), so an
    unperturbed row serializes byte-identically to training/evaluation."""
    def __init__(self, df, feats, train_rows, style="full"):
        from pandas.api.types import is_numeric_dtype, is_bool_dtype
        self.df, self.feats, self.style = df, list(feats), style
        self.r2t = q.row_to_text_fn(self.feats, style)
        self.num = [c for c in self.feats if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
        self.num_pos = np.array([self.feats.index(c) for c in self.num], dtype=int)
        self.col = {c: k for k, c in enumerate(self.num)}
        V0 = df[self.num].to_numpy(dtype="float64", na_value=np.nan)
        self.V0 = np.nan_to_num(V0, nan=0.0, posinf=0.0, neginf=0.0)
        T = self.V0[np.asarray(train_rows)]
        self.sigma = T.std(0); self.lo = T.min(0); self.hi = T.max(0)
        self.isint = np.all(np.mod(T, 1) == 0, axis=0)
        self.int_dtype = np.array([str(df[c].dtype).startswith(("int", "uint", "Int", "UInt")) for c in self.num])

    def noise(self, rows, eps, rng, kind="gaussian", cols=None):
        k = self.num if cols is None else cols
        j = np.array([self.col[c] for c in k], dtype=int)
        base = self.V0[np.asarray(rows)][:, j]
        Z = rng.standard_normal(base.shape) if kind == "gaussian" else rng.uniform(-1.0, 1.0, base.shape)
        return base + eps * self.sigma[j] * Z, j

    def project(self, rows, V, j):
        """format-controlled domain projection: clip to the training range (widened to contain the record's own
        clean value, so eps=0 reproduces the clean record), round integer-valued features"""
        x0 = self.V0[np.asarray(rows)][:, j]
        lo = np.minimum(self.lo[j], x0); hi = np.maximum(self.hi[j], x0)
        V = np.clip(V, lo, hi)
        V[:, self.isint[j]] = np.round(V[:, self.isint[j]])
        return V

    def X(self, Xbase_rows, V, j):
        """classical input: rows of q.numeric_matrix with the perturbed numeric columns replaced (float32)"""
        Xp = np.array(Xbase_rows, dtype=np.float32, copy=True)
        Xp[:, self.num_pos[j]] = np.clip(V, -3.0e38, 3.0e38).astype(np.float32)
        return Xp

    def texts(self, rows, V=None, j=None, mode="format"):
        """serialize rows; V (n x len(j)) replaces numeric columns j. mode='format': integer-dtype columns keep their
        integer type (values must already be projected/rounded), float columns float -> identical formatting to
        clean data. mode='raw': perturbed values are written as floats (rounded to 4 decimals by the template), i.e.
        the unconstrained variant."""
        D = self.df.iloc[np.asarray(rows)].copy()
        if V is not None:
            for kk, jj in enumerate(j):
                c = self.num[jj]; v = V[:, kk]
                if mode == "format" and self.int_dtype[jj]:
                    D[c] = np.round(v).astype(D[c].dtype)
                else:
                    D[c] = v.astype("float64")
        return D.apply(self.r2t, axis=1).tolist()

    def check_clean(self, rows):
        ref = self.df.iloc[np.asarray(rows)].apply(self.r2t, axis=1).tolist()
        j = np.arange(len(self.num))
        got = self.texts(rows, self.V0[np.asarray(rows)][:, j].copy(), j, mode="format")
        return ref == got


# ------------------------------------------------------------------ small utils
def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0.0, c - h)), 4), round(float(min(1.0, c + h)), 4)]


def macro_f1(y_true, y_pred, labels):
    from sklearn.metrics import f1_score
    return round(float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)), 4)


def sha256_file(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(buf), b""): h.update(b)
    return h.hexdigest()


def stratified(idx, y, n, seed, min_per_class=1):
    """same rule as 30_v5_prepare.stratified (deterministic given seed)"""
    rng = np.random.default_rng(seed); idx = np.asarray(idx)
    if len(idx) <= n: return np.sort(idx)
    pick = []
    for c in np.unique(y[idx]):
        ids = idx[y[idx] == c]
        k = max(min_per_class, int(round(len(ids) * n / len(idx))))
        pick += rng.choice(ids, min(k, len(ids)), replace=False).tolist()
    return np.array(sorted(pick))


def dump(obj, p):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False, default=_js)
    os.replace(tmp, p)


def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(type(o))


def load_json(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default
