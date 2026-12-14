#!/usr/bin/env python3
"""QUELL v5 step 53 (CPU, seconds) — on-device costs of the cascades (Section IV-F) from the Jetson measurements.

37_v5_cascade.py computes deferral rates and macro-F1 from the saved prediction files (results/v5/preds, not committed)
and the expected cost per record as  c1 + deferral * c2  (stage 1 always runs; deferred records also run stage 2).
It was run before the Jetson session, with marked placeholder costs. This step
 1. writes the measured batch-1 costs per record and dataset to results/v5/jetson/device_costs_batch1.json
    (latency = mean batch-1 latency in ms, energy = energy net of idle power in mJ; RF/XGBoost/MLP in ONNX Runtime on
    the CPU, ModernBERT in ONNX Runtime on the GPU, Qwen2.5-1.5B/0.5B as GGUF Q8_0 with llama.cpp at the dataset's
    serialized length) — the file 37_v5_cascade.py reads by default (QUELL_COSTS);
 2. recomputes every expected-cost field of results/v5/cascade_<dataset>.json and .csv with these costs from the
    stored per-seed deferral rates (deferral rates and macro-F1 are unchanged).
Usage: python scripts/53_v5_cascade_costs.py"""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "v5"
J = R / "jetson"
DSS = ["edge_iiotset", "ciciot2023", "nbaiot"]
ld = lambda p: json.load(open(p, encoding="utf-8"))


def measured_costs():
    out = {"_source": "Jetson Orin Nano Super, MAXN_SUPER, batch 1; latency_ms = mean batch-1 latency, energy_mJ = "
                      "energy per record net of idle power (results/v5/jetson). Classical detectors: ONNX Runtime, CPU; "
                      "ModernBERT-base: ONNX Runtime, GPU; Qwen2.5: GGUF Q8_0, llama.cpp, at each dataset's length."}
    for ds in DSS:
        s, g = ld(J / f"small_{ds}.json"), ld(J / f"small_{ds}_gpu.json")
        c = {}
        for det in ("rf", "xgb", "mlp"):
            o = s["classic"][det]["onnx_cpu"]
            c[det] = {"latency_ms": o["batch1_latency_ms"]["mean"], "energy_mJ": o["batch1_energy"]["energy_net_mj"]}
        m = g["modernbert"]["cuda"]
        c["ModernBERT-base"] = {"latency_ms": m["batch1_latency_ms"]["mean"], "energy_mJ": m["batch1_energy"]["energy_net_mj"]}
        for name, tag in (("Qwen2.5-1.5B", "qwen15"), ("Qwen2.5-0.5B", "qwen05")):
            f = J / (f"llm_edge_iiotset_{tag}_q8_0_c1.json" if ds == "edge_iiotset"
                     else f"llm_edge_iiotset_{tag}_q8_0_len-{ds}_c1.json")
            d = ld(f)
            c[name] = {"latency_ms": d["latency_ms"]["mean"], "energy_mJ": d["energy_per_record"]["energy_net_mj"]}
        out[ds] = c
    return out


def stat(xs):
    xs = np.array(xs, float)
    return {"mean": round(float(xs.mean()), 5), "sd": round(float(xs.std(ddof=1)) if len(xs) > 1 else 0.0, 5), "n": len(xs)}


def main():
    costs = measured_costs()
    (J / "device_costs_batch1.json").write_text(json.dumps(costs, indent=1, ensure_ascii=False), encoding="utf-8")
    for ds in DSS:
        p = R / f"cascade_{ds}.json"
        c = ld(p)
        c["costs_file"] = "results/v5/jetson/device_costs_batch1.json"
        c["costs_placeholder"] = False
        c["costs_note"] = "expected costs recomputed from the Jetson measurements by 53_v5_cascade_costs.py"
        rows = []
        for name, cas in c["cascades"].items():
            a, b = name.split("->")
            c1, c2 = costs[ds][a], costs[ds][b]
            cas["costs_stage1"], cas["costs_stage2"] = c1, c2
            for kind in ("fixed", "quantile"):
                for i, e in enumerate(cas[kind]):
                    per = []
                    for sd, ps in cas["per_seed"].items():
                        pe = ps[kind][i]
                        for m in ("latency_ms", "energy_mJ"):
                            pe[f"exp_{m}"] = round(c1[m] + pe["deferral"] * c2[m], 4)
                        per.append(pe)
                    for m in ("latency_ms", "energy_mJ"):
                        e[f"exp_{m}"] = stat([pe[f"exp_{m}"] for pe in per])
                    rows.append(dict(dataset=ds, cascade=name, kind=kind,
                                     tau=e["tau"] if kind == "fixed" else e["tau"]["mean"],
                                     target_deferral=e.get("target_deferral", ""),
                                     deferral_mean=e["deferral"]["mean"], deferral_sd=e["deferral"]["sd"],
                                     macro_f1_mean=e["macro_f1"]["mean"], macro_f1_sd=e["macro_f1"]["sd"],
                                     stage1_only_f1=cas["stage1_only_macro_f1"]["mean"],
                                     stage2_only_f1=cas["stage2_only_macro_f1"]["mean"],
                                     exp_latency_ms=e["exp_latency_ms"]["mean"], exp_energy_mJ=e["exp_energy_mJ"]["mean"],
                                     costs_placeholder=False, n_seeds=e["macro_f1"]["n"]))
        p.write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")
        with open(R / f"cascade_{ds}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(ds, "cascades:", len(c["cascades"]), "rows:", len(rows))


if __name__ == "__main__":
    main()
