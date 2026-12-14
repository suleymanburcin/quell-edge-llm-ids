#!/usr/bin/env python3
"""QUELL v5 step 30 (CPU, minutes) — fixed splits and subsets shared by every v5 experiment.

1. N-BaIoT split v5 (reviewer R3.3): grouped by source file (one file = one device x one traffic class),
   but stratified per class so that EVERY class has files in train, validation and test.
   Per class, its files are ordered by name and permuted with seed 42; ~20% go to test, ~20% to
   validation (at least one file each when the class has >=3 files), the rest to training.
   A class with fewer than 3 files is split within its files by row order (60/20/20).
2. For each dataset and each seed in SEEDS: the class-balanced training subset (<=2,000 per class).
3. For each dataset: ONE evaluation subset (Edge-IIoTset: full test partition; CICIoT2023, N-BaIoT:
   class-stratified 60,000 records, seed 0) and ONE stratified on-device subset (3,000 records,
   every class >=20, drawn from the evaluation subset). All detectors and seeds use these.
Outputs: splits/v5/nbaiot_split_v5.npz, splits/v5/<dataset>_subsets.npz, results/v5/protocol_v5.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5 as q


def nbaiot_split(df, label):
    files = df["__srcfile__"].astype(str).values; y = df[label].astype(str).values
    rng = np.random.default_rng(42)
    tr, va, te = [], [], []
    report = {}
    for cls in sorted(pd.unique(y)):
        cf = sorted(pd.unique(files[y == cls]))
        if len(cf) >= 3:
            cf = list(rng.permutation(cf)); n = len(cf)
            n_te = max(1, int(round(0.2 * n))); n_va = max(1, int(round(0.2 * n)))
            f_te, f_va, f_tr = cf[:n_te], cf[n_te:n_te + n_va], cf[n_te + n_va:]
            for part, fs in ((te, f_te), (va, f_va), (tr, f_tr)):
                part += np.where((y == cls) & np.isin(files, fs))[0].tolist()
            report[cls] = dict(mode="file-grouped", train_files=sorted(f_tr), val_files=sorted(f_va), test_files=sorted(f_te))
        else:
            for f in cf:
                ids = np.where((y == cls) & (files == f))[0]          # row order within the file
                a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
                tr += ids[:a].tolist(); va += ids[a:b].tolist(); te += ids[b:].tolist()
            report[cls] = dict(mode="within-file row order 60/20/20", files=cf)
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te)), report


def stratified(idx, y, n, rng, min_per_class=1):
    pick = []
    for c in np.unique(y[idx]):
        ids = idx[y[idx] == c]
        k = max(min_per_class, int(round(len(ids) * n / len(idx))))
        pick += rng.choice(ids, min(k, len(ids)), replace=False).tolist()
    return np.array(sorted(pick))


proto = {"seeds": q.SEEDS, "train_cap": q.TRAIN_CAP, "eval_cap": q.EVAL_CAP, "device_n": q.DEVICE_N,
         "subset_seed": q.SUBSET_SEED, "datasets": {}}
for ds in q.DATASETS:
    df = q.load_df(ds); feats, label = q.features(ds, df, "v5"); y = df[label].astype(str).values
    if ds == "nbaiot":
        tr, va, te, rep = nbaiot_split(df, label)
        np.savez(q.v5dir() / "nbaiot_split_v5.npz", train=tr, val=va, test=te)
        json.dump(rep, open(q.resdir() / "nbaiot_split_v5_files.json", "w"), indent=1)
        missing = sorted(set(pd.unique(y)) - set(pd.unique(y[te])))
        print(f"nbaiot v5 split: train {len(tr):,} val {len(va):,} test {len(te):,} | classes missing in test: {missing}")
        assert not missing, "a class is missing from the test partition"
    tr_idx, te_idx = q.split(ds)
    out = {}
    for s in q.SEEDS:
        rng = np.random.default_rng(s); sel = []
        for cls in sorted(pd.unique(y[tr_idx])):
            ids = tr_idx[y[tr_idx] == cls]
            if len(ids) > q.TRAIN_CAP: ids = rng.choice(ids, q.TRAIN_CAP, replace=False)
            sel += ids.tolist()
        out[f"train_s{s}"] = np.array(sorted(sel))
    rng = np.random.default_rng(q.SUBSET_SEED)
    ev = te_idx if len(te_idx) <= q.EVAL_CAP else stratified(te_idx, y, q.EVAL_CAP, rng)
    out["eval"] = ev
    out["device"] = stratified(ev, y, q.DEVICE_N, np.random.default_rng(q.SUBSET_SEED + 1), min_per_class=20)
    np.savez(q.v5dir() / f"{ds}_subsets.npz", **out)
    proto["datasets"][ds] = {
        "label": label, "n_features": len(feats), "features": feats,
        "n_rows": int(len(df)), "n_train_pool": int(len(tr_idx)), "n_test": int(len(te_idx)),
        "n_eval": int(len(ev)), "n_device": int(len(out["device"])),
        "eval_scope": "full test partition" if len(ev) == len(te_idx) else f"stratified subset of test ({len(ev):,})",
        "classes_in_eval": int(len(np.unique(y[ev]))), "classes_total": int(len(np.unique(y))),
        "n_train_per_seed": {k: int(len(v)) for k, v in out.items() if k.startswith("train_")},
        "sha16": {k: q.sha(v) for k, v in out.items()}}
    print(f"{ds}: {len(feats)} features | eval {len(ev):,} | device {len(out['device']):,} | "
          f"classes in eval {proto['datasets'][ds]['classes_in_eval']}/{proto['datasets'][ds]['classes_total']}", flush=True)
json.dump(proto, open(q.resdir() / "protocol_v5.json", "w"), indent=1)
print("DONE ->", q.resdir() / "protocol_v5.json")
