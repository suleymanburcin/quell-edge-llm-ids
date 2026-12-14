#!/usr/bin/env python3
"""QUELL v5 step 38 (CPU; tokenizer only) — compact serialization cost experiment (reviewer R3.2).

(i) Token-length statistics of the paper's "full" template vs the "compact" template (q.row_to_text_fn: field index
    instead of field name, 3 significant digits, no preamble) for every dataset, with the Qwen2.5 tokenizer, on the
    SAME 3,000 training-pool records that the v5 max-length rule uses (seed 0) and on 3,000 evaluation-subset records
    (seed 0): mean / p50 / p95 / p99 / max, the resulting max_len (p99+16, cap 2,048) and the share of the full length.
(ii) Accuracy of the compact template (optional, GPU): Qwen2.5-1.5B, seed 42, Edge-IIoTset, trained and evaluated by
    32_v5_detect.py with QUELL_SER=compact — the identical recipe, only the template differs. With QUELL_TRAIN=1 this
    script launches exactly that command; otherwise it only prints it. When both detect_*.json files exist the
    full-vs-compact comparison is added to the output.
       QUELL_GPU=0 QUELL_MODEL=Qwen/Qwen2.5-1.5B QUELL_DATASETS=edge_iiotset QUELL_SEED=42 QUELL_SER=compact \
           python scripts/32_v5_detect.py
Output: results/v5/compact_serialization.json
ENV: QUELL_DATASETS (all), QUELL_TOKENIZER (Qwen/Qwen2.5-1.5B), QUELL_TRAIN (0|1), QUELL_GPU
Usage:  python scripts/38_v5_compact.py [--dry-run]
"""
import os, sys, json, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np
import quell_v5 as q

DSS = L.env_list("QUELL_DATASETS", ",".join(q.DATASETS))
TOK = os.environ.get("QUELL_TOKENIZER", "Qwen/Qwen2.5-1.5B")
OUT = q.resdir() / "compact_serialization.json"
N = 3000
CMD = ("QUELL_GPU=${QUELL_GPU:-0} QUELL_MODEL=Qwen/Qwen2.5-1.5B QUELL_DATASETS=edge_iiotset QUELL_SEED=42 "
       "QUELL_SER=compact python scripts/32_v5_detect.py")
DRY = "--dry-run" in sys.argv


def stats(L_):
    L_ = np.asarray(L_)
    return dict(mean=round(float(L_.mean()), 1), p50=float(np.percentile(L_, 50)), p95=float(np.percentile(L_, 95)),
                p99=float(np.percentile(L_, 99)), max=int(L_.max()), n=int(len(L_)),
                max_len_rule=int(min(q.MAXLEN_CAP, int(np.percentile(L_, 99)) + 16)))


tok = None
if not DRY:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
res = L.load_json(OUT, {}); res.update(tokenizer=TOK, n_per_sample=N, train_command=CMD,
                                        templates={"full": "Network traffic flow. <name>=<value 4 d.p.>, ... . Attack type:",
                                                   "compact": "f<i>=<value, 3 significant digits; integers without decimals> ... ->"})
res.setdefault("datasets", {})
for ds in DSS:
    try:
        df = q.load_df(ds)
    except FileNotFoundError:
        L.log(f"{ds}: data not found, skip"); continue
    feats, label = q.features(ds, df, "v5"); sub = q.subsets(ds); tr_pool, _ = q.split(ds)
    rng = np.random.default_rng(q.SUBSET_SEED)
    samples = {"train_pool_maxlen_sample": rng.choice(tr_pool, min(N, len(tr_pool)), replace=False),
               "eval_sample": np.random.default_rng(q.SUBSET_SEED).choice(sub["eval"], min(N, len(sub["eval"])), replace=False)}
    r = dict(n_features=len(feats))
    for style in ("full", "compact"):
        f = q.row_to_text_fn(feats, style); r[style] = {}
        for sname, rows in samples.items():
            T = df.iloc[rows].apply(f, axis=1).tolist()
            r[style][sname] = dict(chars=stats([len(t) for t in T]))
            if tok is not None:
                r[style][sname]["tokens"] = stats([len(tok(t)["input_ids"]) for t in T])
        r[style]["example"] = df.iloc[[samples["eval_sample"][0]]].apply(f, axis=1).iloc[0]
    if tok is not None:
        for sname in samples:
            a, b = r["full"][sname]["tokens"], r["compact"][sname]["tokens"]
            r.setdefault("compact_over_full", {})[sname] = dict(mean=round(b["mean"] / a["mean"], 4), p99=round(b["p99"] / a["p99"], 4),
                                                                max_len=round(b["max_len_rule"] / a["max_len_rule"], 4))
    res["datasets"][ds] = r
    msg = {s: {k: (v["tokens"] if "tokens" in v else v["chars"]) for k, v in r[s].items() if k != "example"} for s in ("full", "compact")}
    L.log(f"{ds} ({len(feats)} features): {json.dumps(msg)[:900]}")
    if DRY: print("  full   :", r["full"]["example"][:300], "\n  compact:", r["compact"]["example"][:300])

# accuracy comparison if both runs exist
full_p = q.resdir() / "detect_edge_iiotset_Qwen2.5-1.5B_s42.json"
comp_p = q.resdir() / "detect_edge_iiotset_Qwen2.5-1.5B_s42_compact.json"
if os.environ.get("QUELL_TRAIN") == "1" and not comp_p.exists() and not DRY:
    L.log(f"QUELL_TRAIN=1 -> {CMD}")
    env = dict(os.environ, QUELL_MODEL="Qwen/Qwen2.5-1.5B", QUELL_DATASETS="edge_iiotset", QUELL_SEED="42", QUELL_SER="compact")
    subprocess.run([sys.executable, str(Path(__file__).parent / "32_v5_detect.py")], env=env, check=True)
cmp = {}
for k, p in (("full", full_p), ("compact", comp_p)):
    if p.exists():
        d = json.load(open(p)); cmp[k] = {x: d.get(x) for x in ("macro_f1_all", "macro_f1_present", "acc", "binary_auroc",
                                                                 "max_len", "len_stats", "train_s", "eval_s", "device_subset_macro_f1")}
res["accuracy_edge_qwen15_s42"] = cmp or "not run yet - see train_command"
if DRY:
    print("DRY RUN (no tokenizer): character statistics only; train command:\n ", CMD); sys.exit(0)
L.dump(res, OUT); L.log(f"-> {OUT} | DONE")
