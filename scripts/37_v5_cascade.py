#!/usr/bin/env python3
"""QUELL v5 step 37 (CPU only, minutes) — two-stage cascade and calibration (reviewer R3.5).

Uses ONLY the prediction files saved by 31 (classical) and 32 (LLM / encoder): results/v5/preds/*.npz
(eval_idx, eval_proba, classes). No model is loaded or retrained.

Cascade per dataset and seed: stage 1 = RF or XGB (separately), stage 2 = Qwen2.5-1.5B or ModernBERT (separately).
  confidence c = max class probability of the stage-1 model (float32 as saved); deferred to stage 2 iff c < float32(tau)
  thresholds: fixed grid {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999} and quantile-based thresholds
  (tau = q-quantile of c, target deferral q in {1, 2, 5, 10, 20, 30, 50} %; actual deferral reported, ties can make
  it differ from the target)
  per tau: deferral rate, cascade macro-F1 (all classes) on the fixed v5 evaluation subset, and expected on-device
  cost per record  E[cost] = c1 + deferral * c2  for latency_ms and energy_mJ, with c1, c2 read from a JSON of
  per-record on-device costs (QUELL_COSTS; default results/v5/jetson/device_costs_batch1.json, the Jetson batch-1
  costs written by 53_v5_cascade_costs.py; before the Jetson session a file with marked PLACEHOLDER values was used,
  and 53_v5_cascade_costs.py replaced those cost fields in the committed cascade files).
Calibration of every available model (stage-1 and stage-2) on the evaluation subset: expected calibration error
  (15 equal-width confidence bins, top-label), multiclass Brier score, reliability-diagram data per seed.
Aggregation: mean +- sd (ddof=1) over the seeds for which BOTH stage files exist.
Output: results/v5/cascade_<ds>.json and results/v5/cascade_<ds>.csv
ENV: QUELL_DATASETS (all with any preds), QUELL_STAGE1 (rf,xgb), QUELL_STAGE2 (Qwen2.5-1.5B,ModernBERT-base),
     QUELL_SEEDS (42,1,2,3,4), QUELL_COSTS
Usage:  python scripts/37_v5_cascade.py
"""
import os, sys, json, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np, pandas as pd
import quell_v5 as q

DSS = L.env_list("QUELL_DATASETS", ",".join(q.DATASETS))
S1 = L.env_list("QUELL_STAGE1", "rf,xgb")
S2 = L.env_list("QUELL_STAGE2", "Qwen2.5-1.5B,ModernBERT-base")
SEEDS = [int(s) for s in L.env_list("QUELL_SEEDS", ",".join(map(str, q.SEEDS)))]
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999]
DEFER_TARGETS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
NBINS = 15
PRED = q.resdir() / "preds"
PLACEHOLDER = q.resdir() / "device_costs_placeholder.json"
MEASURED = q.resdir() / "jetson" / "device_costs_batch1.json"      # Jetson batch-1 costs, written by 53_v5_cascade_costs.py
COSTS = Path(os.environ.get("QUELL_COSTS", MEASURED if MEASURED.exists() else PLACEHOLDER))
METRICS = ("latency_ms", "energy_mJ")


def write_placeholder():
    ph = {"_PLACEHOLDER": True,
          "_note": "PLACEHOLDER VALUES - NOT MEASUREMENTS. Replace with per-record batch-1 on-device costs measured on the "
                   "Jetson (latency in ms, energy in mJ per record) and point QUELL_COSTS to the real file. Structure: "
                   "<dataset or 'default'> -> <detector> -> {latency_ms, energy_mJ}. Detector keys: rf, xgb, mlp, "
                   "Qwen2.5-1.5B, Qwen2.5-0.5B, ModernBERT-base.",
          "default": {"rf": {"latency_ms": 1.0, "energy_mJ": 1.0}, "xgb": {"latency_ms": 1.0, "energy_mJ": 1.0},
                      "mlp": {"latency_ms": 1.0, "energy_mJ": 1.0},
                      "ModernBERT-base": {"latency_ms": 100.0, "energy_mJ": 100.0},
                      "Qwen2.5-0.5B": {"latency_ms": 500.0, "energy_mJ": 500.0},
                      "Qwen2.5-1.5B": {"latency_ms": 1000.0, "energy_mJ": 1000.0}}}
    L.dump(ph, PLACEHOLDER)


def cost_of(costs, ds, det):
    for scope in (ds, "default"):
        if scope in costs and det in costs[scope]: return costs[scope][det]
    return None


def load_pred(ds, name, seed):
    p = PRED / f"{ds}_v5_{name}_s{seed}.npz"
    if not p.exists(): return None
    z = np.load(p, allow_pickle=True)
    return dict(idx=z["eval_idx"], P=z["eval_proba"].astype("float32"), classes=np.asarray(z["classes"]).astype(str), path=p.name)


def calibration(P, classes, ytrue):
    P = P.astype("float64"); conf = P.max(1); pred = classes[P.argmax(1)]; corr = (pred == ytrue).astype(float)
    edges = np.linspace(0, 1, NBINS + 1); b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, NBINS - 1)
    ece, rel = 0.0, []
    for k in range(NBINS):
        m = b == k; n = int(m.sum())
        if n:
            ece += n / len(conf) * abs(corr[m].mean() - conf[m].mean())
        rel.append(dict(lo=round(float(edges[k]), 4), hi=round(float(edges[k + 1]), 4), n=n,
                        mean_conf=round(float(conf[m].mean()), 4) if n else None, acc=round(float(corr[m].mean()), 4) if n else None))
    onehot = (ytrue[:, None] == classes[None, :]).astype(float)
    brier = float(np.mean(np.sum((P - onehot) ** 2, 1)))
    return dict(ece=round(float(ece), 5), brier=round(brier, 5), acc=round(float(corr.mean()), 4),
                mean_conf=round(float(conf.mean()), 4), n=int(len(conf)), n_bins=NBINS, reliability=rel)


def ms(x):
    x = [v for v in x if v is not None]
    if not x: return None
    return dict(mean=round(float(np.mean(x)), 5), sd=round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 5), n=len(x))


if not COSTS.exists():
    if COSTS == PLACEHOLDER: write_placeholder(); L.log(f"wrote {PLACEHOLDER} (PLACEHOLDER costs)")
    else: raise SystemExit(f"QUELL_COSTS file not found: {COSTS}")
costs = json.load(open(COSTS)); is_ph = bool(costs.get("_PLACEHOLDER"))
if is_ph: L.log("WARNING: using PLACEHOLDER device costs - expected-cost columns are not measurements")

for ds in DSS:
    if not list(PRED.glob(f"{ds}_v5_*_s*.npz")): L.log(f"{ds}: no prediction files, skip"); continue
    label = q.meta(ds)["label_col"]
    y = pd.read_parquet(q.root() / "data" / "processed" / f"{ds}.parquet", columns=[label])[label].astype(str).to_numpy()
    y = np.asarray(y, dtype=str)
    classes_all = sorted(np.unique(y).tolist())
    out = dict(dataset=ds, seeds_requested=SEEDS, tau_grid=TAU_GRID, deferral_targets=DEFER_TARGETS,
               costs_file=str(COSTS), costs_placeholder=is_ph,
               cost_model="E[cost per record] = c1 + deferral * c2 (stage 1 always runs; deferred records also run stage 2)",
               confidence="max class probability of the stage-1 model; defer iff confidence < tau",
               calibration={}, cascades={})
    # calibration of every model with predictions
    for name in sorted({*S1, *S2, "mlp"}):
        per = {}
        for s in SEEDS:
            d = load_pred(ds, name, s)
            if d: per[str(s)] = calibration(d["P"], d["classes"], y[d["idx"]])
        if per:
            out["calibration"][name] = dict(ece=ms([v["ece"] for v in per.values()]), brier=ms([v["brier"] for v in per.values()]),
                                            per_seed=per)
            L.log(f"{ds} calibration {name}: ECE={out['calibration'][name]['ece']} Brier={out['calibration'][name]['brier']}")
    rows_csv = []
    for a in S1:
        for b in S2:
            key = f"{a}->{b}"; per = {}
            c1, c2 = cost_of(costs, ds, a), cost_of(costs, ds, b)
            for s in SEEDS:
                d1, d2 = load_pred(ds, a, s), load_pred(ds, b, s)
                if not d1 or not d2: continue
                assert np.array_equal(d1["idx"], d2["idx"]), f"{ds} s{s}: eval rows differ between {a} and {b}"
                yt = y[d1["idx"]]; conf = d1["P"].max(1)
                p1 = d1["classes"][d1["P"].argmax(1)]; p2 = d2["classes"][d2["P"].argmax(1)]
                def point(tau, target=None):
                    dfr = conf < np.float32(tau); pc = np.where(dfr, p2, p1); r = float(dfr.mean())
                    o = dict(tau=round(float(tau), 6), deferral=round(r, 5), macro_f1=L.macro_f1(yt, pc, classes_all),
                             acc=round(float(np.mean(pc == yt)), 5),
                             stage1_acc_on_kept=round(float(np.mean(p1[~dfr] == yt[~dfr])), 5) if (~dfr).any() else None,
                             stage2_acc_on_deferred=round(float(np.mean(p2[dfr] == yt[dfr])), 5) if dfr.any() else None)
                    if target is not None: o["target_deferral"] = target
                    for mtr in METRICS:
                        if c1 and c2 and mtr in c1 and mtr in c2: o[f"exp_{mtr}"] = round(c1[mtr] + r * c2[mtr], 4)
                    return o
                per[str(s)] = dict(stage1_only=L.macro_f1(yt, p1, classes_all), stage2_only=L.macro_f1(yt, p2, classes_all),
                                   fixed=[point(t) for t in TAU_GRID],
                                   quantile=[point(float(np.quantile(conf.astype("float64"), t)), t) for t in DEFER_TARGETS],
                                   files=[d1["path"], d2["path"]])
            if not per: L.log(f"{ds} {key}: no seed with both prediction files"); continue
            agg = dict(seeds=sorted(per, key=int), costs_stage1=c1, costs_stage2=c2,
                       stage1_only_macro_f1=ms([v["stage1_only"] for v in per.values()]),
                       stage2_only_macro_f1=ms([v["stage2_only"] for v in per.values()]), fixed=[], quantile=[])
            for kind, n in (("fixed", len(TAU_GRID)), ("quantile", len(DEFER_TARGETS))):
                for k in range(n):
                    pts = [v[kind][k] for v in per.values()]
                    e = dict(tau=ms([p["tau"] for p in pts]) if kind == "quantile" else pts[0]["tau"],
                             deferral=ms([p["deferral"] for p in pts]), macro_f1=ms([p["macro_f1"] for p in pts]))
                    if kind == "quantile": e["target_deferral"] = pts[0]["target_deferral"]
                    for mtr in METRICS:
                        if f"exp_{mtr}" in pts[0]: e[f"exp_{mtr}"] = ms([p[f"exp_{mtr}"] for p in pts])
                    agg[kind].append(e)
                    rows_csv.append(dict(dataset=ds, cascade=key, kind=kind,
                                         tau=e["tau"] if kind == "fixed" else e["tau"]["mean"],
                                         target_deferral=e.get("target_deferral", ""),
                                         deferral_mean=e["deferral"]["mean"], deferral_sd=e["deferral"]["sd"],
                                         macro_f1_mean=e["macro_f1"]["mean"], macro_f1_sd=e["macro_f1"]["sd"],
                                         stage1_only_f1=agg["stage1_only_macro_f1"]["mean"],
                                         stage2_only_f1=agg["stage2_only_macro_f1"]["mean"],
                                         exp_latency_ms=(e.get("exp_latency_ms") or {}).get("mean", ""),
                                         exp_energy_mJ=(e.get("exp_energy_mJ") or {}).get("mean", ""),
                                         costs_placeholder=is_ph, n_seeds=e["macro_f1"]["n"]))
            agg["per_seed"] = per; out["cascades"][key] = agg
            best = max(agg["fixed"], key=lambda e: e["macro_f1"]["mean"])
            L.log(f"{ds} {key}: seeds={agg['seeds']} stage1={agg['stage1_only_macro_f1']['mean']} "
                  f"stage2={agg['stage2_only_macro_f1']['mean']} | best fixed tau={best['tau']} "
                  f"F1={best['macro_f1']['mean']} deferral={best['deferral']['mean']}")
    L.dump(out, q.resdir() / f"cascade_{ds}.json")
    if rows_csv:
        with open(q.resdir() / f"cascade_{ds}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
    L.log(f"-> {q.resdir() / f'cascade_{ds}.json'} (+ .csv, {len(rows_csv)} rows)")
L.log("DONE")
