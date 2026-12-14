"""v5 tables: build every cell of Tables III, IV, VIII, IX and X from results/v5 (no value typed by hand).

    python scripts/48_v5_tables.py            # writes results/v5/tables/*.csv and cells.json
    python scripts/48_v5_tables.py --check    # rebuilds and compares with the committed results/v5/tables/cells.json

Also writes the paired seed-level differences quoted in Section IV-A (results/v5/tables/paired_ci.csv).
Needs numpy, pandas, scipy."""
import glob, json, os, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "v5"
OUT = R / "tables"

DSN = {"edge_iiotset": "Edge-IIoTset", "ciciot2023": "CICIoT2023", "nbaiot": "N-BaIoT"}
DETS = ["rf", "xgb", "mlp", "modernbert", "qwen15"]
DN = {"rf": "RF", "xgb": "XGBoost", "mlp": "MLP", "modernbert": "ModernBERT", "qwen15": "Qwen2.5-1.5B"}
f3 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
pc = lambda x: f"{100 * x:.1f}"
load = lambda name: json.load(open(R / name, encoding="utf-8"))


# ------------------------------------------------------------------ Table III (macro-F1 over seeds)
def seed_table():
    rows = []
    for f in glob.glob(str(R / "detect_*.json")):
        m = re.match(r"detect_(.+?)_(ModernBERT-base|Qwen2\.5-1\.5B|Qwen2\.5-0\.5B|Llama-3\.2-1B)_s(\d+)(_noid)?\.json",
                     os.path.basename(f))
        d = json.load(open(f))
        rows.append((m[1] + ("_noid" if m[4] else ""), m[2], int(m[3]), d["macro_f1_all"]))
    for f in glob.glob(str(R / "classic_*.json")):
        c = json.load(open(f))
        ds = c["dataset"] + ("" if c["featset"] == "v5" else "_noid")
        for k, v in c["runs"].items():
            a, s = k.split("_s")
            rows.append((ds, a.upper(), int(s), v["macro_f1_all"]))
    return pd.DataFrame(rows, columns=["ds", "model", "seed", "f1"])


def table3(df):
    T = df.groupby(["ds", "model"]).f1.agg(["count", "mean", "std"])

    def cell(ds, m):
        if (ds, m) not in T.index:
            return "—"
        r = T.loc[(ds, m)]
        return f"{r['mean']:.3f} ± {r['std']:.3f}" if r["count"] > 1 else f"{r['mean']:.3f}†"

    order = ["XGB", "RF", "MLP", "ModernBERT-base", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Llama-3.2-1B"]
    names = {"XGB": "XGBoost", "RF": "Random forest"}
    rows = [[names.get(m, m)] + [cell(ds, m) for ds in ["edge_iiotset", "edge_iiotset_noid", "ciciot2023", "nbaiot"]]
            for m in order]
    return rows, T


def paired(df):
    out = []
    pairs = [("edge_iiotset", "Qwen2.5-1.5B", "XGB"), ("edge_iiotset", "Qwen2.5-1.5B", "RF"),
             ("edge_iiotset", "ModernBERT-base", "XGB"), ("edge_iiotset", "Qwen2.5-1.5B", "ModernBERT-base"),
             ("ciciot2023", "ModernBERT-base", "XGB"), ("ciciot2023", "Qwen2.5-1.5B", "XGB"),
             ("ciciot2023", "Qwen2.5-1.5B", "ModernBERT-base"), ("nbaiot", "Qwen2.5-1.5B", "XGB"),
             ("nbaiot", "ModernBERT-base", "XGB")]
    for ds, a, b in pairs:
        p = df[df.ds == ds].pivot_table(index="seed", columns="model", values="f1")[[a, b]].dropna()
        d = p[a] - p[b]
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        out.append(dict(dataset=ds, a=a, b=b, n_seeds=len(d), mean_diff=round(d.mean(), 4),
                        ci95_lo=round(d.mean() - h, 4), ci95_hi=round(d.mean() + h, 4)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Table IV (quantization, Edge-IIoTset, seed 42)
def table4():
    q = load("quant_edge_iiotset_qwen15_s42.json")
    rob = load("robustness_edge_iiotset_s42.json")["detectors"]
    rows = []
    for key, label, dk in [("nf4", "NF4, trained detector (QLoRA)", "qwen15"),
                           ("fp16", "FP16, merged into de-quantized base", "qwen15@fp16"),
                           ("int8", "LLM.int8() of the merged model", "qwen15@int8")]:
        ag = 1.0 if key == "nf4" else q["agreement_with_nf4"][key]
        agree = "—" if key == "nf4" else (f"{100 * ag:.2f}" if ag > 0.999 else f"{100 * ag:.1f}")
        v = rob[dk]
        rows.append([label, f"{q[key]['macro_f1_all']:.4f}", f"{q[key]['acc']:.4f}", agree,
                     f"{v['noise_format']['macro_f1'][1]:.3f}", pc(v["evasion_format"]["evasion_rate"])])
    return rows


# ------------------------------------------------------------------ Table VIII (unseen attacks)
def table8():
    G = {ds: load(f"generalization_{ds}.json") for ds in DSN}

    def s(ds, d, key, stat="mean"):
        """mean / min over the held-out folds, from the unrounded fold values (the summary block is rounded)"""
        vals = []
        for f in G[ds]["folds"].values():
            if d not in f:
                continue
            if key == "auroc_unseen":
                vals.append(f[d]["auroc_unseen"])
            else:                                   # unseen_recall_at_fpr0.01_val
                vals.append(f[d]["recall_at_fpr_val_threshold"]["0.01"]["unseen_recall"])
        if not vals:
            return None
        return float(np.mean(vals)) if stat == "mean" else float(np.min(vals))

    def fold(f, d, key):
        v = G["nbaiot"]["folds"].get(f, {}).get(d)
        return None if v is None else v.get(key)

    def r1(f, d):
        v = G["nbaiot"]["folds"].get(f, {}).get(d)
        return None if v is None else v["recall_at_fpr_val_threshold"]["0.01"]["unseen_recall"]

    return [
        ["Edge-IIoTset, 14 classes: AUROC (mean)"] + [f3(s("edge_iiotset", d, "auroc_unseen")) for d in DETS],
        ["  recall at 1% FPR (mean)"] + [f3(s("edge_iiotset", d, "unseen_recall_at_fpr0.01_val")) for d in DETS],
        ["CICIoT2023, 7 families: AUROC (mean)"] + [f3(s("ciciot2023", d, "auroc_unseen")) for d in DETS],
        ["  lowest family"] + [f3(s("ciciot2023", d, "auroc_unseen", "min")) for d in DETS],
        ["  recall at 1% FPR (mean)"] + [f3(s("ciciot2023", d, "unseen_recall_at_fpr0.01_val")) for d in DETS],
        ["N-BaIoT: gafgyt held out, AUROC"] + [f3(fold("gafgyt", d, "auroc_unseen")) for d in DETS],
        ["  mirai held out, AUROC"] + [f3(fold("mirai", d, "auroc_unseen")) for d in DETS],
        ["  recall at 1% FPR (gafgyt / mirai)"] + [f"{r1('gafgyt', d):.2f} / {r1('mirai', d):.2f}" for d in DETS],
    ]


# ------------------------------------------------------------------ Table IX (noise and Eq. (7) evasion)
def table9():
    rows = []
    for ds in DSN:
        rb = load(f"robustness_{ds}_s42.json")["detectors"]
        for d in DETS:
            v = rb[d]
            rows.append([f"{DN[d]} ({DSN[ds]})", f3(v["noise_format"]["macro_f1"][0]),
                         f3(v["noise_unconstrained"]["macro_f1"][1]), f3(v["noise_format"]["macro_f1"][1]),
                         f3(v["noise_format"]["macro_f1"][-1]), pc(v["evasion_unconstrained"]["evasion_rate"]),
                         pc(v["evasion_format"]["evasion_rate"])])
    return rows


# ------------------------------------------------------------------ Table X (HSJ, matched setting of 100 records)
MATCHED = "n100_it20_ev300_ie100_is200"


def table10():
    rows = []
    for ds in DSN:
        runs = load(f"hsj_{ds}_s42.json")["runs"]
        for d in DETS:
            v = runs.get(f"{d}|{MATCHED}")
            if v is None:
                continue
            rows.append([f"{DN[d]} ({DSN[ds]})", str(v["n_no_valid_start"]), str(v["success"]["0.1"]["k"]),
                         str(v["success"]["0.3"]["k"]), str(v["success"]["1.0"]["k"]),
                         str(v["success_unbounded_hsj"]["k"])])
    return rows


HEAD = {"t3": ["Detector", "Edge-IIoTset", "Edge-IIoTset, 45 features (control)", "CICIoT2023", "N-BaIoT"],
        "t4": ["Format", "Macro-F1", "Acc.", "Agree. (%)", "F1, eps = 0.1", "Evasion (%)"],
        "t8": ["Setting"] + [DN[d] for d in DETS],
        "t9": ["Detector (dataset)", "Clean", "Unconstr. eps 0.1", "Format eps 0.1", "Format eps max",
               "Evasion unconstr. (%)", "Evasion format (%)"],
        "t10": ["Detector (dataset)", "No valid start", "Evaded 0.1 sigma", "Evaded 0.3 sigma", "Evaded 1 sigma",
                "Evaded unbounded"]}
NAMES = {"t3": "table03_macro_f1", "t4": "table04_quantization", "t8": "table08_unseen_attacks",
         "t9": "table09_noise_evasion", "t10": "table10_hsj"}


# ------------------------------------------------------------------ Tables V-VII (Jetson Orin Nano Super, results/v5/jetson)
JD = R / "jetson"
jl = lambda n: json.load(open(JD / n, encoding="utf-8"))
GB = lambda mb: f"{mb / 1024:.1f}"
MODELS = [("qwen15", "Qwen2.5-1.5B"), ("qwen05", "Qwen2.5-0.5B")]
FMTS = [("f16", "F16"), ("q8_0", "Q8_0"), ("q4_k_m", "Q4_K_M")]


def gguf_sizes():
    out = {}
    for line in open(JD / "gguf_sizes.txt"):
        m = re.search(r"\s(\d+)\s+\S+\s+\d+\s+[\d:]+\s+\S*/(qwen\d+)/model-(\w+)\.gguf", line)
        if m:
            out[(m[2], m[3])] = int(m[1])
    return out


def llm(m, f, sub=""):
    d = jl(f"llm_edge_iiotset_{m}_{f}{sub}_c1.json")
    return None if d.get("status") == "failed" else d


def lat_e(d):        # "latency ms / net energy J"
    return "—" if d is None else f"{d['latency_ms']['mean']:.0f} / {d['energy_per_record']['energy_net_mj'] / 1000:.2f}"


def table5():
    sz = gguf_sizes(); rows = []
    for m, mn in MODELS:
        for f, fn in FMTS:
            d = llm(m, f)
            file_gib = f"{sz[(m, f)] / 2**30:.2f}"
            if d is None:   # embedding request aborted (CUDA out of memory); memory of the completion run at N-BaIoT lengths
                nb = llm(m, f, "_len-nbaiot")
                rows.append([f"{mn} {fn}", file_gib, GB(nb["server_vmhwm_mb"]) + "*", GB(nb["power"]["ram_peak_mb"]) + "*", "no†",
                             "✗", "✓"])
            else:
                sysg = d["power"]["ram_peak_mb"] / 1024        # computed device classes: peak incl. OS <= 3.0 / 14 GiB
                rows.append([f"{mn} {fn}", file_gib, GB(d["server_vmhwm_mb"]), GB(d["power"]["ram_peak_mb"]), "✓",
                             "✓" if sysg <= 3.0 else "✗", "✓" if sysg <= 14 else "✗"])
    return rows


def table6():
    rows = []
    for m, mn in MODELS:
        for f, fn in FMTS:
            d = llm(m, f)
            f1 = "—†" if d is None else f"{d['metrics']['macro_f1_all']:.3f} ({100 * d['agreement_with_fp16_merged']:.1f}%)"
            rows.append([f"{mn} {fn}", f1, lat_e(d), lat_e(llm(m, f, "_len-ciciot2023")), lat_e(llm(m, f, "_len-nbaiot"))])
    return rows


def table7():
    S = {ds: jl(f"small_{ds}.json") for ds in DSN}; G = {ds: jl(f"small_{ds}_gpu.json") for ds in DSN}
    f1 = {d: T3MEAN[("edge_iiotset", d)] for d in T3MEAN_KEYS}

    def cls(det, ds):
        o = S[ds]["classic"][det]["onnx_cpu"]
        return f"{o['batch1_latency_ms']['mean']:.2f} / {o['batch1_energy']['energy_net_mj']:.2f}"

    def mb(src, ds):
        mm = (S if src == "cpu" else G)[ds]["modernbert"]["cpu" if src == "cpu" else "cuda"]
        return f"{mm['batch1_latency_ms']['mean']:,.0f} / {mm['batch1_energy']['energy_net_mj']:,.0f}"

    def q(m, ds):
        d = llm(m, "q8_0", "" if ds == "edge_iiotset" else f"_len-{ds}")
        return f"{d['latency_ms']['mean']:.0f} / {d['energy_per_record']['energy_net_mj']:,.0f}"

    def thr_cls(det):
        return f"{S['edge_iiotset']['classic'][det]['onnx_cpu']['batched_throughput_per_s']:,.0f}"

    def thr_mb(src):
        mm = (S if src == "cpu" else G)["edge_iiotset"]["modernbert"]["cpu" if src == "cpu" else "cuda"]
        return f"{mm.get('batched_throughput_per_s', mm.get('batched16_throughput_per_s')):.1f}"

    def thr_q(m):
        return f"{max(jl(f'llm_edge_iiotset_{m}_q8_0_c{k}.json')['throughput_per_s'] for k in (1, 2, 4)):.1f}"

    rows = []
    for det, name in [("rf", "Random forest (ONNX)"), ("xgb", "XGBoost (ONNX)"), ("mlp", "MLP (ONNX)")]:
        rows.append([name, f1[det.upper()]] + [cls(det, ds) for ds in DSN] + [thr_cls(det)])
    for src, name in [("gpu", "ModernBERT (ONNX, GPU)"), ("cpu", "ModernBERT (ONNX, CPU)")]:
        rows.append([name, f1["ModernBERT-base"]] + [mb(src, ds) for ds in DSN] + [thr_mb(src)])
    for m, name, key in [("qwen05", "Qwen2.5-0.5B Q8_0 (GPU)", "Qwen2.5-0.5B"), ("qwen15", "Qwen2.5-1.5B Q8_0 (GPU)", "Qwen2.5-1.5B")]:
        rows.append([name, f1[key]] + [q(m, ds) for ds in DSN] + [thr_q(m)])
    return rows


T3MEAN, T3MEAN_KEYS = {}, ["RF", "XGB", "MLP", "ModernBERT-base", "Qwen2.5-0.5B", "Qwen2.5-1.5B"]
HEAD.update({"t5": ["Detector (GGUF)", "File (GiB)", "Server peak (GiB)", "System peak (GiB)", "8 GB (meas.)", "4 GB (comp.)", "16 GB (comp.)"],
             "t6": ["Detector (GGUF)", "Macro-F1 (agree.)", "Edge-IIoTset", "CICIoT2023", "N-BaIoT"],
             "t7": ["Detector (runtime)", "Macro-F1", "Edge-IIoTset", "CICIoT2023", "N-BaIoT", "Records/s"]})
NAMES.update({"t5": "table05_llm_memory", "t6": "table06_llm_device", "t7": "table07_device_cost"})


# ------------------------------------------------------------------ per-class F1 (RQ1), mean over seeds, released as CSV
def per_class():
    rows = []
    for f in glob.glob(str(R / "detect_*.json")):
        m = re.match(r"detect_(.+?)_(ModernBERT-base|Qwen2\.5-1\.5B|Qwen2\.5-0\.5B|Llama-3\.2-1B)_s(\d+)(_noid)?\.json",
                     os.path.basename(f))
        if m[4]:
            continue
        for c, v in json.load(open(f))["per_class_f1"].items():
            rows.append((m[1], m[2], int(m[3]), c, v))
    for f in glob.glob(str(R / "classic_*_v5.json")):
        cl = json.load(open(f))
        for k, v in cl["runs"].items():
            a, sd = k.split("_s")
            for c, x in v["per_class_f1"].items():
                rows.append((cl["dataset"], a.upper(), int(sd), c, x))
    df = pd.DataFrame(rows, columns=["dataset", "detector", "seed", "class", "f1"])
    return df.groupby(["dataset", "class", "detector"]).f1.mean().unstack("detector").round(3)


def main():
    df = seed_table()
    t3, T = table3(df)
    for (ds, mo), r in T.iterrows():
        T3MEAN[(ds, mo)] = f"{r['mean']:.3f}"
    cells = {"t3": t3, "t4": table4(), "t5": table5(), "t6": table6(), "t7": table7(),
             "t8": table8(), "t9": table9(), "t10": table10()}
    if "--check" in sys.argv:
        ref = json.load(open(OUT / "cells.json", encoding="utf-8"))
        bad = [(k, i, a, b) for k in cells for i, (a, b) in enumerate(zip(cells[k], ref[k])) if a != b]
        bad += [(k, "rows", len(cells[k]), len(ref[k])) for k in cells if len(cells[k]) != len(ref[k])]
        for b in bad:
            print("DIFF", b)
        print("check:", "OK, every cell matches" if not bad else f"{len(bad)} differences")
        sys.exit(1 if bad else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(cells, open(OUT / "cells.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, rows in cells.items():
        pd.DataFrame(rows, columns=HEAD[k]).to_csv(OUT / f"{NAMES[k]}.csv", index=False)
    T.reset_index().round(4).to_csv(OUT / "seed_summary.csv", index=False)
    paired(df).to_csv(OUT / "paired_ci.csv", index=False)
    per_class().to_csv(OUT / "per_class_f1.csv")
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
