#!/usr/bin/env python3
"""QUELL v5 step 31 (CPU) — classical detectors and the MLP under the shared v5 protocol.

Detectors: random forest (300 trees, class-balanced), XGBoost (300 trees, depth 8, hist), and a
multilayer perceptron (StandardScaler -> 256-128 ReLU, Adam, early stopping) — R3.4 "small neural network".
For every dataset x seed (5 seeds) the SAME training rows and the SAME evaluation subset as the LLMs
(splits/v5/<ds>_subsets.npz). Inputs are float32, no clipping; the saved model is the model that is
exported to the Jetson (R3.3 / audit B2).
Edge-IIoTset is also run with the v4 identifier-free set ("noid") to report the R4.1 control.
Outputs: models/v5/classic/<ds>_<featset>_<det>_s<seed>.joblib
         results/v5/preds/<ds>_<featset>_<det>_s<seed>.npz  (eval + device probabilities)
         results/v5/classic_<ds>_<featset>.json
ENV: QUELL_DATASETS (default all), QUELL_DETS (rf,xgb,mlp), QUELL_SEEDS (default 42,1,2,3,4),
     QUELL_NJOBS (threads for RF/XGB, default 1; the YPB container has a 4-core CPU quota)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, joblib
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5 as q
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb

DSS = os.environ.get("QUELL_DATASETS", ",".join(q.DATASETS)).split(",")
DETS = os.environ.get("QUELL_DETS", "rf,xgb,mlp").split(",")
SEEDS = [int(s) for s in os.environ.get("QUELL_SEEDS", ",".join(map(str, q.SEEDS))).split(",")]
NJOBS = int(os.environ.get("QUELL_NJOBS", "1"))
MOD = q.root() / "models" / "v5" / "classic"; MOD.mkdir(parents=True, exist_ok=True)
PRED = q.resdir() / "preds"; PRED.mkdir(parents=True, exist_ok=True)


def make(det, seed, K):
    if det == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=NJOBS, class_weight="balanced", random_state=seed)
    if det == "xgb":
        return xgb.XGBClassifier(n_estimators=300, max_depth=8, n_jobs=NJOBS, tree_method="hist", random_state=seed,
                                 num_class=K, objective="multi:softprob", eval_metric="mlogloss")
    if det == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                             solver="adam", batch_size=256, learning_rate_init=1e-3, max_iter=200,
                             early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=seed))
    raise ValueError(det)


for ds in DSS:
    df = q.load_df(ds); sub = q.subsets(ds)
    for fs in (["v5", "noid"] if ds == "edge_iiotset" else ["v5"]):
        feats, label = q.features(ds, df, fs); y = df[label].astype(str).values
        X = q.numeric_matrix(df, feats); classes_all = sorted(np.unique(y).tolist())
        OUT = q.resdir() / f"classic_{ds}_{fs}.json"
        res = json.load(open(OUT)) if OUT.exists() else {"dataset": ds, "featset": fs, "n_features": len(feats), "runs": {}}
        ev, dv = sub["eval"], sub["device"]
        for det in DETS:
            for s in SEEDS:
                key = f"{det}_s{s}"
                if key in res["runs"]: print(f"skip {ds}/{fs}/{key}"); continue
                q.set_all_seeds(s); tr = sub[f"train_s{s}"]
                le = LabelEncoder().fit(y[tr]); K = len(le.classes_)
                m = make(det, s, K); t = time.time()
                m.fit(X[tr], le.transform(y[tr]))
                t_fit = time.time() - t
                P = m.predict_proba(X[ev]); pred = le.inverse_transform(P.argmax(1))
                r = q.metrics(y[ev], pred, classes_all, proba=P, classes_model=le.classes_, benign=q.BENIGN[ds])
                Pd = m.predict_proba(X[dv]); r["device_subset_macro_f1"] = q.metrics(
                    y[dv], le.inverse_transform(Pd.argmax(1)), classes_all)["macro_f1_all"]
                r["fit_s"] = round(t_fit, 1)
                tag = f"{ds}_{fs}_{det}_s{s}"
                joblib.dump({"model": m, "classes": le.classes_, "feats": feats}, MOD / f"{tag}.joblib", compress=3)
                np.savez_compressed(PRED / f"{tag}.npz", eval_idx=ev, eval_proba=P.astype("float32"),
                                    device_idx=dv, device_proba=Pd.astype("float32"), classes=le.classes_)
                res["runs"][key] = r; json.dump(res, open(OUT, "w"), indent=1)
                print(f"{ds}/{fs} {key}: macroF1={r['macro_f1_all']} (present {r['macro_f1_present']}) "
                      f"device={r['device_subset_macro_f1']} fit={t_fit:.0f}s", flush=True)
        # summary
        summ = {}
        for det in DETS:
            v = [res["runs"][f"{det}_s{s}"]["macro_f1_all"] for s in q.SEEDS if f"{det}_s{s}" in res["runs"]]
            if v: summ[det] = dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4), n=len(v))
        res["summary"] = summ; json.dump(res, open(OUT, "w"), indent=1)
        print(f"== {ds}/{fs}: {summ}", flush=True)
print("DONE")
