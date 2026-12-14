#!/usr/bin/env python3
"""QUELL v5 step 54 (CPU, seconds) — check every number printed in the text of the manuscript (abstract, Sections III-VI,
table notes) against the committed result files, and the method settings stated in Section III against the code.
Tables III-X themselves are checked cell by cell by `48_v5_tables.py --check`.

Each check pairs the string printed in the manuscript with the value recomputed from results/v5 (or read from the
scripts) and formatted as printed. With --manuscript <file.docx|file.txt> the printed strings are also searched in the
manuscript text (accepted version: tracked deletions ignored).
Usage: python scripts/54_v5_verify_text.py [--manuscript paper.docx]"""
import ast, glob, json, re, sys, zipfile, html
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, J, T, S = ROOT / "results" / "v5", ROOT / "results" / "v5" / "jetson", ROOT / "results" / "v5" / "tables", ROOT / "scripts"
ld = lambda p: json.load(open(p, encoding="utf-8"))
CHECKS = []


def chk(where, printed, value):
    CHECKS.append((where, printed, value))


f2, f3 = (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")
pc1 = lambda x: f"{100 * x:.1f}%"
thou = lambda x: f"{x:,.0f}"
gib = lambda mb: f"{mb / 1024:.1f} GiB"
rng = lambda a, b, f=f3, sep="–": f"{f(a)}{sep}{f(b)}"

# ------------------------------------------------------------------------------------------------ data
ss = pd.read_csv(T / "seed_summary.csv")
mean = lambda ds, m: float(ss[(ss.ds == ds) & (ss.model == m)]["mean"].iloc[0])
sd = lambda ds, m: float(ss[(ss.ds == ds) & (ss.model == m)]["std"].iloc[0])
ms = lambda ds, m: f"{mean(ds, m):.3f} ± {sd(ds, m):.3f}"
import importlib.util
_sp = importlib.util.spec_from_file_location("t48", S / "48_v5_tables.py"); t48 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(t48)
from scipy import stats
_seed = t48.seed_table()
def _paired_raw(ds, a, b):
    p = _seed[_seed.ds == ds].pivot_table(index="seed", columns="model", values="f1")[[a, b]].dropna()
    d = p[a] - p[b]; h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return pd.Series(dict(mean_diff=d.mean(), ci95_lo=d.mean() - h, ci95_hi=d.mean() + h))
def paired(ds, a, b):
    r = _paired_raw(ds, a, b)
    sg = lambda x: ("+" if x > 0.00049 else ("−" if x < -0.00049 else "−")) + f"{abs(x):.3f}"
    sg0 = lambda x: (f"{x:.3f}" if x >= 0 else f"−{abs(x):.3f}")
    return f"{sg(r.mean_diff)} [{sg0(r.ci95_lo)}, {sg0(r.ci95_hi)}]"
def _per_class_raw():
    rows = []
    for f in glob.glob(str(R / "detect_*.json")):
        m = re.match(r"detect_(.+?)_(ModernBERT-base|Qwen2\.5-1\.5B|Qwen2\.5-0\.5B|Llama-3\.2-1B)_s(\d+)(_noid)?\.json", Path(f).name)
        if m[4]: continue
        for c, v in ld(f)["per_class_f1"].items(): rows.append((m[1], m[2], int(m[3]), c, v))
    for f in glob.glob(str(R / "classic_*_v5.json")):
        cl = ld(f)
        for k, v in cl["runs"].items():
            a, sd_ = k.split("_s")
            for c, x in v["per_class_f1"].items(): rows.append((cl["dataset"], a.upper(), int(sd_), c, x))
    df = pd.DataFrame(rows, columns=["dataset", "detector", "seed", "class", "f1"])
    return df.groupby(["dataset", "class", "detector"]).f1.mean().unstack("detector").reset_index()
pcf = _per_class_raw()
def cls(ds, c, dets):
    row = pcf[(pcf.dataset == ds) & (pcf["class"] == c)].iloc[0]
    return [float(row[d]) for d in dets if not pd.isna(row[d])]
ALL7 = ["Llama-3.2-1B", "MLP", "ModernBERT-base", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "RF", "XGB"]
proto = ld(R / "protocol_v5.json")

def acc_mean(ds, det):
    vals = []
    for f in glob.glob(str(R / f"detect_{ds}_{det}_s*.json")):
        if "_noid" not in f: vals.append(ld(f)["acc"])
    if not vals:
        c = ld(R / f"classic_{ds}_v5.json")
        vals = [v["acc"] for k, v in c["runs"].items() if k.startswith(det.lower() + "_s")]
    return float(np.mean(vals))

# ------------------------------------------------------------------------------------------------ abstract / Sec. I
rob = {ds: ld(R / f"robustness_{ds}_s42.json")["detectors"] for ds in ("edge_iiotset", "ciciot2023", "nbaiot")}
ev = lambda ds, d, v="format": rob[ds][d][f"evasion_{v}"]["evasion_rate"]
chk("Abstract: random-search evasion of the LLM", "11% and 17%", f"{100 * ev('edge_iiotset', 'qwen15'):.0f}% and {100 * ev('ciciot2023', 'qwen15'):.0f}%")
sm = {ds: ld(J / f"small_{ds}.json") for ds in ("edge_iiotset", "ciciot2023", "nbaiot")}
gp = {ds: ld(J / f"small_{ds}_gpu.json") for ds in ("edge_iiotset", "ciciot2023", "nbaiot")}
onnx = lambda ds, d: sm[ds]["classic"][d]["onnx_cpu"]
q15 = ld(J / "llm_edge_iiotset_qwen15_q8_0_c1.json"); q05 = ld(J / "llm_edge_iiotset_qwen05_q8_0_c1.json")
x_lat, x_e = onnx("edge_iiotset", "xgb")["batch1_latency_ms"]["mean"], onnx("edge_iiotset", "xgb")["batch1_energy"]["energy_net_mj"]
r100 = lambda x: f"{round(x, -2):,.0f}"
chk("Abstract/IV-C/VI: latency ratio 1.5B Q8_0 vs XGBoost", "3,800 times the latency", f"{r100(q15['latency_ms']['mean'] / x_lat)} times the latency")
chk("Abstract/IV-C/VI: net-energy ratio", "9,200 times the net energy", f"{r100(q15['energy_per_record']['energy_net_mj'] / x_e)} times the net energy")
chk("IV-C: ratios for the 0.5B detector", "(1,700 and 3,900 times", f"({r100(q05['latency_ms']['mean'] / x_lat)} and {r100(q05['energy_per_record']['energy_net_mj'] / x_e)} times")

# ------------------------------------------------------------------------------------------------ IV-A
E, C, N, EN = "edge_iiotset", "ciciot2023", "nbaiot", "edge_iiotset_noid"
em = [mean(E, m) for m in ALL7]
chk("IV-A: Edge spread", "within 0.017 macro-F1 of one another (0.732–0.749)",
    f"within {max(em) - min(em):.3f} macro-F1 of one another ({rng(min(em), max(em))})")
chk("IV-A: XGBoost Edge", "XGBoost is highest (0.749 ± 0.002)", f"XGBoost is highest ({ms(E, 'XGB')})")
chk("IV-A: paired Qwen-XGB Edge", "−0.009, 95% CI [−0.015, −0.003]", paired(E, "Qwen2.5-1.5B", "XGB").replace(" [", ", 95% CI ["))
chk("IV-A: paired Qwen-RF Edge", "+0.003 [−0.002, 0.007]", paired(E, "Qwen2.5-1.5B", "RF"))
chk("IV-A: paired Qwen-BERT Edge", "−0.001 [−0.008, 0.007]", paired(E, "Qwen2.5-1.5B", "ModernBERT-base"))
chk("IV-A: control column trees", "the tree ensembles reach 0.885–0.895", f"the tree ensembles reach {rng(mean(EN, 'RF'), mean(EN, 'XGB'))}")
chk("IV-A: control column transformers", "0.892 (ModernBERT) and 0.900 (Qwen2.5-1.5B, one seed)",
    f"{mean(EN, 'ModernBERT-base'):.3f} (ModernBERT) and {mean(EN, 'Qwen2.5-1.5B'):.3f} (Qwen2.5-1.5B, one seed)")
nq = int(ss[(ss.ds == EN) & (ss.model == "Qwen2.5-1.5B")]["count"].iloc[0])
chk("IV-A: control Qwen seeds", "one seed", "one seed" if nq == 1 else f"{nq} seeds")
hard = sum((cls(E, c, ALL7) for c in ["SQL_injection", "Password", "Ransomware", "Uploading", "DDoS_HTTP"]), [])
chk("IV-A: hardest Edge classes", "per-class F1 0.40–0.66", f"per-class F1 {rng(min(hard), max(hard), f2)}")
chk("IV-A: CICIoT ModernBERT", "ModernBERT reaches 0.819 ± 0.004", f"ModernBERT reaches {ms(C, 'ModernBERT-base')}")
chk("IV-A: CICIoT Qwen", "Qwen2.5-1.5B 0.804 ± 0.016", f"Qwen2.5-1.5B {ms(C, 'Qwen2.5-1.5B')}")
chk("IV-A: CICIoT XGB", "against 0.772 ± 0.005 for XGBoost", f"against {ms(C, 'XGB')} for XGBoost")
chk("IV-A: paired CICIoT", "+0.047 [0.040, 0.054] and +0.032 [0.010, 0.055]",
    f"{paired(C, 'ModernBERT-base', 'XGB')} and {paired(C, 'Qwen2.5-1.5B', 'XGB')}")
RARE = ["Backdoor_Malware", "Recon-PingSweep", "SqlInjection", "XSS", "BrowserHijacking", "CommandInjection", "Uploading_Attack"]
sup, _sec = {}, None
for line in open(R / "class_support_rare.txt", encoding="utf-8"):
    if line.startswith("== "): _sec = line[3:].strip()
    m = re.match(r"(\S+)\s+(\d+)\s+(\d+)\s*$", line)
    if m and _sec == C and m[1] in RARE: sup[m[1]] = (int(m[2]), int(m[3]))
te, tr = [sup[c][0] for c in RARE], [sup[c][1] for c in RARE]
chk("IV-A: rare classes", "only 36 of the 60,000 evaluation records (1–8 per class) and 21–121 training records each",
    f"only {sum(te)} of the {proto['datasets'][C]['n_eval']:,} evaluation records ({min(te)}–{max(te)} per class) and {min(tr)}–{max(tr)} training records each")
rest = pcf[(pcf.dataset == C) & (~pcf["class"].isin(RARE))]
chk("IV-A: remaining 27 classes", "over the remaining 27 classes XGBoost and ModernBERT are equal (0.916 vs. 0.912)",
    f"over the remaining {len(rest)} classes XGBoost and ModernBERT are equal ({rest.XGB.mean():.3f} vs. {rest['ModernBERT-base'].mean():.3f})")
nb = [mean(N, m) for m in ["RF", "XGB", "ModernBERT-base", "Qwen2.5-1.5B", "Qwen2.5-0.5B"]]
chk("IV-A: N-BaIoT ceiling", "(0.993–0.996;", f"({rng(min(nb), max(nb))};")
chk("IV-A: paired N-BaIoT", "Qwen2.5-1.5B vs. XGBoost −0.000 [−0.001, 0.001]", "Qwen2.5-1.5B vs. XGBoost " + paired(N, "Qwen2.5-1.5B", "XGB"))
amb = open(R / "edge_label_ambiguity.txt", encoding="utf-8").read()
m41 = re.search(r"v5 41 features .*?(\d+) of (\d+) \(([\d.]+)\) \| majority-label oracle macro-F1=([\d.]+) acc=([\d.]+)", amb)
m45 = re.search(r"noid 45 features .*?(\d+) of (\d+) \(([\d.]+)\) \| majority-label oracle macro-F1=([\d.]+) acc=([\d.]+)", amb)
chk("IV-A/Abstract: ambiguous share", "57.3% of the test records", f"{100 * int(m41[1]) / int(m41[2]):.1f}% of the test records")
chk("IV-A: accuracy bound", "bounded at 0.779 (macro-F1 0.754", f"bounded at {float(m41[5]):.3f} (macro-F1 {float(m41[4]):.3f}")
accs = [acc_mean(E, d) for d in ["Llama-3.2-1B", "MLP", "ModernBERT-base", "Qwen2.5-0.5B", "Qwen2.5-1.5B"]] + \
       [acc_mean(E, d) for d in ["rf", "xgb"]]
bound = float(m41[5])
chk("IV-A: detector accuracy", "the detectors reach 0.765–0.773, i.e., within 0.006–0.014 of the bound",
    f"the detectors reach {rng(min(accs), max(accs))}, i.e., within {bound - max(accs):.3f}–{bound - min(accs):.3f} of the bound")
chk("IV-A: with the four fields", "drops to 10.9% and the bound rises to 0.987",
    f"drops to {100 * int(m45[1]) / int(m45[2]):.1f}% and the bound rises to {float(m45[5]):.3f}")
for c, lab in [("Password", "Password (0.40–0.50)"), ("SQL_injection", "SQL injection (0.40–0.48)"), ("Ransomware", "ransomware (0.52–0.56)"),
               ("Uploading", "uploading (0.55–0.56)"), ("Port_Scanning", "port scanning (0.62–0.70)")]:
    v = cls(E, c, ALL7); name = lab.split(" (")[0]
    chk(f"IV-A per-class: {c}", lab, f"{name} ({rng(min(v), max(v), f2)})")
mlp_nb = pcf[(pcf.dataset == N)].set_index("class")["MLP"]
weak = mlp_nb[mlp_nb < 0.5]
chk("IV-A per-class: N-BaIoT MLP weak classes", "gafgyt TCP and UDP floods, 0.39 and 0.27",
    "gafgyt TCP and UDP floods, " + " and ".join(f2(weak[k]) for k in sorted(weak.index, key=lambda k: ("udp" in k.lower()))))
oth = pcf[(pcf.dataset == N)][[d for d in ALL7 if d != "MLP"]].min().min()
chk("IV-A per-class: only the MLP has weak N-BaIoT classes", "On N-BaIoT only the MLP has weak classes",
    "On N-BaIoT only the MLP has weak classes" if oth >= 0.5 else f"another detector has F1 {oth:.2f}")
sq, ps = cls(C, "SqlInjection", ["Qwen2.5-1.5B", "ModernBERT-base", "XGB"]), cls(C, "Recon-PingSweep", ["Qwen2.5-1.5B", "ModernBERT-base", "XGB"])
chk("IV-A per-class: SQL injection CICIoT", "SQL injection 0.72 for Qwen2.5-1.5B and ModernBERT vs. 0.25 for XGBoost",
    f"SQL injection {f2(sq[0])} for Qwen2.5-1.5B and ModernBERT{'' if f2(sq[0]) == f2(sq[1]) else ' ' + f2(sq[1])} vs. {f2(sq[2])} for XGBoost")
chk("IV-A per-class: ping sweep", "ping sweep 0.80 vs. 0.33", f"ping sweep {f2(max(ps[0], ps[1]))} vs. {f2(ps[2])}")
chk("Table III note: Edge test partition", "(31,567 records)", f"({proto['datasets'][E]['n_eval']:,} records)")
chk("Table III note: subsets", "(60,000 and 59,999 records)", f"({proto['datasets'][C]['n_eval']:,} and {proto['datasets'][N]['n_eval']:,} records)")
chk("Table III note: training cap", "at most 2,000 records per class", f"at most {proto['train_cap']:,} records per class")
nl = int(ss[(ss.ds == E) & (ss.model == "Llama-3.2-1B")]["count"].iloc[0])
chk("Table III note / III-E: Llama seeds", "(Llama-3.2-1B: three)", "(Llama-3.2-1B: three)" if nl == 3 else f"(Llama-3.2-1B: {nl})")

# ------------------------------------------------------------------------------------------------ IV-B
qt = ld(R / "quant_edge_iiotset_qwen15_s42.json")
chk("IV-B: FP16 vs NF4", "(macro-F1 0.7352 vs. 0.7351;", f"(macro-F1 {qt['fp16']['macro_f1_all']:.4f} vs. {qt['nf4']['macro_f1_all']:.4f};")
chk("IV-B: FP16 agreement", "for 99.99% of the records", f"for {100 * qt['agreement_with_nf4']['fp16']:.2f}% of the records")
chk("IV-B: INT8 changes", "LLM.int8() changes 9.2% of the predictions and raises macro-F1 by 0.018",
    f"LLM.int8() changes {100 * (1 - qt['agreement_with_nf4']['int8']):.1f}% of the predictions and raises macro-F1 by "
    f"{qt['int8']['macro_f1_all'] - qt['nf4']['macro_f1_all']:.3f}")
fl = open(R / "int8_flips_ambiguity.txt", encoding="utf-8").read()
mf = re.search(r"flipped: (\d+) of \d+ \| on ambiguous records: (\d+)", fl)
chk("IV-B: flips on ambiguous records", "2,896 of the 2,902 changed predictions", f"{int(mf[2]):,} of the {int(mf[1]):,} changed predictions")
u = re.findall(r"(nf4|int8) macroF1 all=[\d.]+\s+unique only=([\d.]+)", fl)
chk("IV-B: unambiguous records", "both formats reach the same macro-F1 (0.995)",
    "both formats reach the same macro-F1 (" + "/".join(sorted({f"{float(x):.3f}" for _, x in u})) + ")")
e = rob[E]
nz = [e[k]["noise_format"]["macro_f1"][1] for k in ("qwen15", "qwen15@fp16", "qwen15@int8")]
evs = [e[k]["evasion_format"]["evasion_rate"] for k in ("qwen15", "qwen15@fp16", "qwen15@int8")]
chk("IV-B: noise across formats", "the three formats reach 0.25–0.27 macro-F1", f"the three formats reach {rng(min(nz), max(nz), f2)} macro-F1")
chk("IV-B: evasion across formats", "succeeds for 10.5–11.1% of the attack records",
    f"succeeds for {100 * min(evs):.1f}–{100 * max(evs):.1f}% of the attack records")
chk("Table IV note: device subset", "on the device subset (3,002 records)", f"on the device subset ({proto['datasets'][E]['n_device']:,} records)")

# ------------------------------------------------------------------------------------------------ IV-C, Table V-VII
def llm(m, f, sub=""):
    d = ld(J / f"llm_edge_iiotset_{m}_{f}{sub}_c1.json"); return None if d.get("status") == "failed" else d
ok_runs = [llm(m, f) for m in ("qwen15", "qwen05") for f in ("f16", "q8_0", "q4_k_m")]
ok_runs = [d for d in ok_runs if d]
srv = [d["server_vmhwm_mb"] for d in ok_runs]; sysm = [d["power"]["ram_peak_mb"] for d in ok_runs]
chk("IV-C: server memory", "using 1.4–2.6 GiB in the inference server", f"using {min(srv) / 1024:.1f}–{gib(max(srv))} in the inference server")
chk("IV-C: system memory", "and 2.3–3.4 GiB of system memory", f"and {min(sysm) / 1024:.1f}–{gib(max(sysm))} of system memory")
sizes = {}
for line in open(J / "gguf_sizes.txt"):
    m = re.search(r"\s(\d+)\s+\S+\s+\d+\s+[\d:]+\s+\S*/(qwen\d+)/model-(\w+)\.gguf", line)
    if m: sizes[(m[2], m[3])] = int(m[1])
chk("IV-C: F16 weights", "its 2.9 GiB of weights load", f"its {sizes[('qwen15', 'f16')] / 2**30:.1f} GiB of weights load")
# system memory after the F16 1.5B model loaded: plateau of RAM in tegra_watch between load and the failed request
tw = []
for line in open(J / "tegra_watch.log", errors="ignore"):
    m = re.match(r"2026-12-13 (19:09:(0[89]|[1-3]\d|4[0-4])).*?RAM (\d+)/", line)
    if m: tw.append(int(m[3]))
chk("IV-C: system memory with the F16 1.5B model loaded (19:09:08-19:09:44)", "(4.2 GiB of system memory in use)",
    f"({np.median(tw) / 1024:.1f} GiB of system memory in use)")
f16 = ld(J / "llm_edge_iiotset_qwen15_f16_c1.json")
chk("IV-C/Table V: F16 1.5B first request", "aborts with a CUDA out-of-memory error",
    "aborts with a CUDA out-of-memory error" if f16.get("status") == "failed" and "cuMemCreate" in json.dumps(f16.get("server_log_tail", "")) else "?")
nbf = llm("qwen15", "f16", "_len-nbaiot")
chk("Table VI: F16 1.5B at N-BaIoT lengths", "775 / 11.69", f"{nbf['latency_ms']['mean']:.0f} / {nbf['energy_per_record']['energy_net_mj'] / 1000:.2f}")
cl_sys = [onnx(ds, d)["power_batch1"]["ram_peak_mb"] for ds in sm for d in ("rf", "xgb", "mlp") if not (ds == C and d == "rf")]
chk("IV-C: classical system memory", "the board used 0.9–1.7 GiB of system memory", f"the board used {min(cl_sys) / 1024:.1f}–{gib(max(cl_sys))} of system memory")
crf = onnx(C, "rf")
chk("IV-C: CICIoT2023 RF", "(a 547 MB model, 3.6 GiB)", f"(a {sm[C]['classic']['rf']['model_file_mb']:.0f} MB model, {gib(crf['power_batch1']['ram_peak_mb'])})")
bert_sys = [gp[ds]["modernbert"]["cuda"]["power_batch1"]["ram_peak_mb"] for ds in gp]
chk("IV-C: ModernBERT GPU memory", "with ModernBERT on the GPU 2.3–3.5 GiB at batch 1", f"with ModernBERT on the GPU {min(bert_sys) / 1024:.1f}–{gib(max(bert_sys))} at batch 1")
bcpu = [sm[ds]["modernbert"]["cpu"]["batch1_latency_ms"]["mean"] for ds in sm]
chk("IV-C/VII: ModernBERT on the CPU", "takes 0.7–4.6 s per record", f"takes {min(bcpu) / 1000:.1f}–{max(bcpu) / 1000:.1f} s per record")
dev = {(m, f): llm(m, f) for m in ("qwen15", "qwen05") for f in ("f16", "q8_0", "q4_k_m")}
ag = lambda m, f: f"{100 * dev[(m, f)]['agreement_with_fp16_merged']:.1f}%"
chk("IV-C: agreement 0.5B", "on 100% (F16) and 98.1% (Q8_0)", f"on {ag('qwen05', 'f16').replace('.0%', '%')} (F16) and {ag('qwen05', 'q8_0')} (Q8_0)")
chk("IV-C: agreement 1.5B Q8_0", "at Q8_0 on 91.5%", f"at Q8_0 on {ag('qwen15', 'q8_0')}")
d8 = dev[("qwen15", "q8_0")]
chk("IV-C: macro-F1 on the same records", "(0.748 vs. 0.729)", f"({d8['metrics']['macro_f1_all']:.3f} vs. {d8['fp16_merged_on_same_rows']['macro_f1_all']:.3f})")
d4 = dev[("qwen15", "q4_k_m")]; d54 = dev[("qwen05", "q4_k_m")]
chk("IV-C: Q4_K_M 1.5B", "Q4_K_M lowers its macro-F1 to 0.638 (84.4% agreement)", f"Q4_K_M lowers its macro-F1 to {d4['metrics']['macro_f1_all']:.3f} ({ag('qwen15', 'q4_k_m')} agreement)")
chk("IV-C: Q4_K_M 0.5B", "loses little (0.724, 86.4%)", f"loses little ({d54['metrics']['macro_f1_all']:.3f}, {ag('qwen05', 'q4_k_m')})")
chk("Table VI note: FP16 on the same records", "0.729 for the 1.5B and 0.730 for the 0.5B detector",
    f"{d8['fp16_merged_on_same_rows']['macro_f1_all']:.3f} for the 1.5B and {dev[('qwen05', 'q8_0')]['fp16_merged_on_same_rows']['macro_f1_all']:.3f} for the 0.5B detector")
chk("IV-C: Q4 not faster", "(272 vs. 240 ms", f"({d4['latency_ms']['mean']:.0f} vs. {d8['latency_ms']['mean']:.0f} ms")
L = lambda m, sub: (llm(m, "q8_0", sub) or {})["latency_ms"]["mean"]
chk("IV-C: 1.5B by length", "needs 240 and 243 ms per record", f"needs {L('qwen15', ''):.0f} and {L('qwen15', '_len-ciciot2023'):.0f} ms per record")
chk("IV-C: 1.5B N-BaIoT", "and 805 ms at N-BaIoT lengths", f"and {L('qwen15', '_len-nbaiot'):.0f} ms at N-BaIoT lengths")
chk("IV-C: 0.5B by length", "needs 105, 106 and 314 ms", f"needs {L('qwen05', ''):.0f}, {L('qwen05', '_len-ciciot2023'):.0f} and {L('qwen05', '_len-nbaiot'):.0f} ms")
rt = [L("qwen15", s) / L("qwen05", s) for s in ("", "_len-ciciot2023")]
en = lambda m: llm(m, "q8_0")["energy_per_record"]["energy_net_mj"]
chk("IV-C: 0.5B vs 1.5B (Edge-IIoTset, CICIoT2023 lengths)", "about 2.3 times less time at about 0.4 of the energy",
    f"about {np.mean(rt):.1f} times less time at about {en('qwen05') / en('qwen15'):.1f} of the energy")
tok = lambda sub: llm("qwen15", "q8_0", sub)["prompt_tokens"]["mean"]
chk("IV-C: length scaling", "(4.2 times the tokens take 3.3 times as long)",
    f"({tok('_len-nbaiot') / tok(''):.1f} times the tokens take {L('qwen15', '_len-nbaiot') / L('qwen15', ''):.1f} times as long)")
cs = ld(R / "compact_serialization.json")["datasets"]
ratio = [cs[ds]["compact"]["eval_sample"]["tokens"]["mean"] / cs[ds]["full"]["eval_sample"]["tokens"]["mean"] for ds in cs]
chk("IV-C: compact template", "shortens the records to 0.56–0.74 of their length", f"shortens the records to {rng(min(ratio), max(ratio), f2)} of their length")
chk("IV-C: compact Edge tokens", "(Edge-IIoTset: 209 instead of 354 tokens)",
    f"(Edge-IIoTset: {cs[E]['compact']['eval_sample']['tokens']['mean']:.0f} instead of {cs[E]['full']['eval_sample']['tokens']['mean']:.0f} tokens)")
lb = L("qwen15", "") * min(ratio[0], 1.0)
chk("IV-C: compact lower bound", "more than 140 ms per Edge-IIoTset record", f"more than {int(lb // 10 * 10)} ms per Edge-IIoTset record")
pw = [d["power"]["mean_w"] for d in map(ld, glob.glob(str(J / "llm_*.json"))) if d.get("status") != "failed"]   # every decoder run
chk("IV-C: board power", "The board draws 16–21 W while a decoder runs", f"The board draws {min(pw):.0f}–{max(pw):.0f} W while a decoder runs")
idle = ld(J / "idle_power.json")
chk("IV-C: idle power", "against 6.0 W at idle", f"against {idle['mean_w']:.1f} W at idle")
chk("III-G: idle power", "(6.03 W, measured for 60 s", f"({idle['mean_w']:.2f} W, measured for {idle['seconds']} s")
chk("III-G/Table V note: OS at idle", "(0.9 GiB at idle", f"({idle['ram_peak_mb'] / 1024:.1f} GiB at idle")
thr = lambda m, c: ld(J / f"llm_edge_iiotset_{m}_q8_0_c{c}.json")["throughput_per_s"]
chk("IV-C: concurrency 1.5B", "serves 4.2 records/s with one request and 4.0 with four", f"serves {thr('qwen15', 1):.1f} records/s with one request and {thr('qwen15', 4):.1f} with four")
chk("IV-C: concurrency 0.5B", "and the 0.5B detector 9.5 and 9.0", f"and the 0.5B detector {thr('qwen05', 1):.1f} and {thr('qwen05', 4):.1f}")
chk("IV-C: GPU utilization", "(96% utilization)", f"({q15['power']['gpu_util_mean']:.0f}% utilization)")
c4 = ld(J / "llm_edge_iiotset_qwen15_q8_0_c4.json")
chk("IV-C: server memory with 4 requests", "grows from 2.6 to 4.7 GiB", f"grows from {q15['server_vmhwm_mb'] / 1024:.1f} to {gib(c4['server_vmhwm_mb'])}")
# prompt-cache growth: slope of RAM+swap during the run that reset the board, per record served
pts = []
for line in open(J / "tegra_watch.log", errors="ignore"):
    m = re.match(r"2026-12-13 19:(2[4-6]):(\d\d).*?RAM (\d+)/\d+MB.*?SWAP (\d+)/", line)
    if m:
        t = int(m[1]) * 60 + int(m[2])
        if 24 * 60 + 45 <= t <= 26 * 60 + 30: pts.append((t, int(m[3]) + int(m[4])))
rel = [l.split()[0].split(".") for l in open(J / "crash_server_qwen15_q4_k_m_len-nbaiot.log") if "release:" in l]
rel = [int(a) * 60 + int(b) + int(c) / 1000 for a, b, c, _ in rel]
rate = (len(rel) - 1) / (rel[-1] - rel[0])
slope = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0] / rate
chk("IV-C: prompt-cache growth per N-BaIoT record", "about 40 MB per 1,500-token record", f"about {round(slope, -1):.0f} MB per 1,500-token record")
chk("IV-C: 8 GB default cache", "(up to 8 GiB)", "(up to 8 GiB)")   # llama.cpp default --cache-ram 8192 MiB (run.log / PROVENANCE)
sk = sm[N]["modernbert"]["cpu"]
chk("IV-C: ModernBERT N-BaIoT CPU batch", "measured with batches of 4", "measured with batches of 4" if any("batched4" in k or k == "power_batched" for k in sk) and not any("batched16" in k for k in sk) else "?")
chk("Table VI note: token means", "(mean 354, 354 and 1,503 tokens)",
    f"(mean {tok(''):.0f}, {tok('_len-ciciot2023'):.0f} and {thou(tok('_len-nbaiot'))} tokens)")
sk_rf = sm[E]["classic"]["rf"]["python"]["batch1_latency_ms"]["mean"]
chk("IV-C: RF through scikit-learn", "the same random forest takes 47 ms per record through scikit-learn", f"the same random forest takes {sk_rf:.0f} ms per record through scikit-learn")
chk("IV-C: RF in ONNX", "but 0.04 ms in ONNX Runtime", f"but {onnx(E, 'rf')['batch1_latency_ms']['mean']:.2f} ms in ONNX Runtime")
bt = onnx(E, "xgb")["batched_throughput_per_s"] if "batched_throughput_per_s" in onnx(E, "xgb") else None
t7 = pd.read_csv(T / "table07_device_cost.csv")
xthr = float(str(t7[t7["Detector (runtime)"] == "XGBoost (ONNX)"]["Records/s"].iloc[0]).replace(",", ""))
chk("IV-C: batched XGBoost throughput", "(52,000 records/s for XGBoost)", f"({round(xthr, -3):,.0f} records/s for XGBoost)")
chk("IV-C: four orders of magnitude", "four orders of magnitude below batched tree inference",
    ("four" if 4 <= np.log10(xthr / thr("qwen15", 1)) < 5 else "?") + " orders of magnitude below batched tree inference")
bg = gp[E]["modernbert"]["cuda"]
chk("IV-C: ModernBERT GPU vs 1.5B", "about three times faster than the 1.5B decoder (79 vs. 240 ms) at less than half its energy",
    f"about {'three' if round(q15['latency_ms']['mean'] / bg['batch1_latency_ms']['mean']) == 3 else '?'} times faster than the 1.5B decoder "
    f"({bg['batch1_latency_ms']['mean']:.0f} vs. {q15['latency_ms']['mean']:.0f} ms) at "
    + ("less than half its energy" if bg["batch1_energy"]["energy_net_mj"] < 0.5 * q15["energy_per_record"]["energy_net_mj"] else "?"))
cas = ld(R / "cascade_ciciot2023.json")["cascades"]["xgb->ModernBERT-base"]
q10 = [q for q in cas["quantile"] if q["target_deferral"] == 0.1][0]
cg = gp[C]["modernbert"]["cuda"]
chk("IV-C/IV-F: cascade cost", "costs on average 5.9 ms and 82 mJ per record, against 58 ms and 817 mJ for ModernBERT alone",
    f"costs on average {q10['exp_latency_ms']['mean']:.1f} ms and {q10['exp_energy_mJ']['mean']:.0f} mJ per record, against "
    f"{cg['batch1_latency_ms']['mean']:.0f} ms and {cg['batch1_energy']['energy_net_mj']:.0f} mJ for ModernBERT alone")

# ------------------------------------------------------------------------------------------------ IV-D
gen = {ds: ld(R / f"generalization_{ds}.json") for ds in (E, C, N)}
fv = lambda ds, d, key: [f[d]["auroc_unseen"] if key == "auroc" else f[d]["recall_at_fpr_val_threshold"]["0.01"]["unseen_recall"]
                         for f in gen[ds]["folds"].values() if d in f]      # unrounded fold values, as in Table VIII
emin = min(min(fv(E, d, "auroc")) for d in ("rf", "xgb", "mlp", "modernbert", "qwen15"))
erec = min(min(fv(E, d, "rec")) for d in ("rf", "xgb", "mlp", "modernbert", "qwen15"))
chk("IV-D: Edge saturated", "(AUROC ≥ 0.995, recall 1.0 at 1% false-positive rate)",
    "(AUROC ≥ 0.995, recall 1.0 at 1% false-positive rate)" if emin >= 0.995 and erec >= 0.9995 else f"(AUROC min {emin}, recall min {erec})")
am = lambda d: float(np.mean(fv(C, d, "auroc")))
chk("IV-D: CICIoT ModernBERT", "(mean AUROC 0.961, lowest 0.892 for Spoofing)",
    f"(mean AUROC {am('modernbert'):.3f}, lowest {min(fv(C, 'modernbert', 'auroc')):.3f} for "
    + min(gen[C]["folds"], key=lambda f: gen[C]["folds"][f]["modernbert"]["auroc_unseen"]) + ")")
chk("IV-D: CICIoT others", "random forest (0.945), XGBoost (0.936) and the MLP (0.876)",
    f"random forest ({am('rf'):.3f}), XGBoost ({am('xgb'):.3f}) and the MLP ({am('mlp'):.3f})")
r1 = lambda d: float(np.mean(fv(C, d, "rec")))
chk("IV-D: recall at 1% FPR", "(0.69 vs. 0.61 for XGBoost and 0.57 for the random forest)",
    f"({r1('modernbert'):.2f} vs. {r1('xgb'):.2f} for XGBoost and {r1('rf'):.2f} for the random forest)")
fn = gen[N]["folds"]
au = lambda f, d: fn[f][d]["auroc_unseen"]
chk("IV-D: mirai held out", "detect a held-out mirai perfectly (AUROC 1.000), whereas the MLP and ModernBERT do not (0.88)",
    f"detect a held-out mirai perfectly (AUROC {min(au('mirai', d) for d in ('rf', 'xgb', 'qwen15')):.3f}), whereas the MLP and ModernBERT do not "
    f"({'/'.join(sorted({f2(au('mirai', d)) for d in ('mlp', 'modernbert')}))})")
chk("IV-D: gafgyt held out", "every detector exceeds 0.97", "every detector exceeds 0.97" if min(au("gafgyt", d) for d in fn["gafgyt"]) > 0.97 else "?")
chk("IV-D: Qwen N-BaIoT", "almost perfectly (0.999 and 1.000)", f"almost perfectly ({au('gafgyt', 'qwen15'):.3f} and {au('mirai', 'qwen15'):.3f})")
t8 = pd.read_csv(T / "table08_unseen_attacks.csv").set_index("Setting")
rr = t8.loc["  recall at 1% FPR (gafgyt / mirai)", "RF"]
chk("IV-D: N-BaIoT recall range", "ranges from 0.33 (gafgyt) to 1.00 (mirai)", "ranges from {} (gafgyt) to {} (mirai)".format(*rr.split(" / ")))

# ------------------------------------------------------------------------------------------------ IV-E
nf = lambda ds, d, i=1: rob[ds][d]["noise_format"]["macro_f1"][i]
chk("IV-E: Edge format noise", "macro-F1 falls to 0.25 (Qwen2.5-1.5B) and 0.35 (ModernBERT) on Edge-IIoTset, against 0.51 (random forest) and 0.46 (XGBoost)",
    f"macro-F1 falls to {f2(nf(E, 'qwen15'))} (Qwen2.5-1.5B) and {f2(nf(E, 'modernbert'))} (ModernBERT) on Edge-IIoTset, against {f2(nf(E, 'rf'))} (random forest) and {f2(nf(E, 'xgb'))} (XGBoost)")
chk("IV-E: N-BaIoT format noise", "on N-BaIoT to 0.07 and 0.04 against 0.49 and 0.39",
    f"on N-BaIoT to {f2(nf(N, 'qwen15'))} and {f2(nf(N, 'modernbert'))} against {f2(nf(N, 'rf'))} and {f2(nf(N, 'xgb'))}")
un = [rob[ds][d]["noise_unconstrained"]["macro_f1"][1] for ds in (C, N) for d in ("qwen15", "modernbert")]
chk("IV-E: unconstrained", "(≤ 0.06 on CICIoT2023 and N-BaIoT)", f"(≤ {max(un):.2f} on CICIoT2023 and N-BaIoT)")
w = lambda ds: rob[ds]["qwen15"]["evasion_format"]
fw = lambda x: f"{100 * x['evasion_rate']:.1f}% [{100 * x['wilson95'][0]:.1f}, {100 * x['wilson95'][1]:.1f}]"
chk("IV-E: evasion Edge", "11.0% [9.0, 13.4]", fw(w(E)))
chk("IV-E: evasion CICIoT", "17.2% [14.7, 19.9]", fw(w(C)))
oth = max(ev(ds, d) for ds in (E, C) for d in ("rf", "xgb", "mlp", "modernbert"))
chk("IV-E: other detectors", "whereas every other detector stays below 1%", "whereas every other detector stays below 1%" if oth < 0.01 else f"max {oth}")
chk("IV-E: N-BaIoT evasion", "(random forest 37%, XGBoost 67%, both transformers 100%)",
    f"(random forest {100 * ev(N, 'rf'):.0f}%, XGBoost {100 * ev(N, 'xgb'):.0f}%, both transformers "
    + (f"{100 * ev(N, 'qwen15'):.0f}%" if ev(N, "qwen15") == ev(N, "modernbert") else "?") + ")")
chk("IV-E: MLP on N-BaIoT", "all detectors except the MLP are easily evaded", "all detectors except the MLP are easily evaded" if ev(N, "mlp") < 0.01 else "?")
spec = ld(R / "robustness_edge_iiotset_s42.json")["evasion_spec"]
excl = max(rob[ds][d][f"evasion_{v}"]["n_excluded_clean_benign"] for ds in rob for d in rob[ds] for v in ("format", "unconstrained") if "@" not in d)
chk("Table IX note: evasion protocol", "share of 800 attack records classified as benign under at least one of 20 uniform perturbations of 0.3σ",
    f"share of {spec['n_attack_records']} attack records classified as benign under at least one of {spec['tries']} uniform perturbations of {spec['eps']}σ")
chk("Table IX note: excluded", "(at most two per detector)", "(at most two per detector)" if excl <= 2 else f"(at most {excl})")
chk("Table IX note: device subsets", "(Edge-IIoTset 3,002, CICIoT2023 3,173, N-BaIoT 3,003 records)",
    f"(Edge-IIoTset {proto['datasets'][E]['n_device']:,}, CICIoT2023 {proto['datasets'][C]['n_device']:,}, N-BaIoT {proto['datasets'][N]['n_device']:,} records)")
rj = ld(R / "robustness_edge_iiotset_s42.json")
chk("Table IX note: numeric features", "On Edge-IIoTset 34 of the 41 features are numeric", f"On Edge-IIoTset {len(rj['numeric_features'])} of the {rj['n_features']} features are numeric")
hs = {ds: ld(R / f"hsj_{ds}_s42.json")["runs"] for ds in (E, C, N)}
full = lambda ds, d: hs[ds][f"{d}|n300_it50_ev1000_ie100_is1000"]
small = lambda ds, d: hs[ds][f"{d}|n100_it20_ev300_ie100_is200"]
chk("IV-E: HSJ Qwen Edge", "is evaded for 10 of 100 records within one standard deviation (6 within 0.1σ)",
    f"is evaded for {small(E, 'qwen15')['success']['1.0']['k']} of {small(E, 'qwen15')['n_attacked']} records within one standard deviation ({small(E, 'qwen15')['success']['0.1']['k']} within 0.1σ)")
chk("IV-E: HSJ full budget", "XGBoost for 45.7% and 92.7% and the random forest for 7.0% and 34.7%",
    f"XGBoost for {pc1(full(C, 'xgb')['success']['1.0']['rate'])[:-1]}% and {pc1(full(N, 'xgb')['success']['1.0']['rate'])[:-1]}% and the random forest for "
    f"{pc1(full(C, 'rf')['success']['1.0']['rate'])[:-1]}% and {pc1(full(N, 'rf')['success']['1.0']['rate'])[:-1]}%")
mb = small(C, "modernbert")
chk("IV-E: HSJ ModernBERT CICIoT", "(0 of 99; HopSkipJump succeeds for 87 records only with larger perturbations)",
    f"({mb['success']['1.0']['k']} of {mb['n_attacked']}; HopSkipJump succeeds for {mb['success_unbounded_hsj']['k']} records only with larger perturbations)")
chk("Table X note: Edge at full budget", "Edge-IIoTset 0 of 300", f"Edge-IIoTset {max(full(E, d)['success']['1.0']['k'] for d in ('rf', 'xgb'))} of {full(E, 'rf')['n_attacked']}")
h = small(C, "rf")["hsj"]; hf = full(C, "rf")["hsj"]
chk("Table X note: HSJ settings", "20 iterations, 300 evaluations and 200 initial candidates", f"{h['max_iter']} iterations, {h['max_eval']} evaluations and {h['init_size']} initial candidates")
chk("Table X note: full-budget settings", "(300 records, 50 iterations, 1,000 evaluations)", f"({full(C, 'rf')['n_attacked']} records, {hf['max_iter']} iterations, {hf['max_eval']:,} evaluations)")
hj = ld(R / "hsj_edge_iiotset_s42.json")
chk("III-H: controllable Edge fields", "nine size, length, timing and identifier fields", "nine size, length, timing and identifier fields" if len(hj["controllable_features"]) == 9 else f"{len(hj['controllable_features'])} fields")
chk("III-H: controllable CICIoT fields", "on CICIoT2023 18 size, rate and timing statistics", f"on CICIoT2023 {len(ld(R / 'hsj_ciciot2023_s42.json')['controllable_features'])} size, rate and timing statistics")
chk("III-H: controllable N-BaIoT fields", "on N-BaIoT the 70 mean and variance statistics", f"on N-BaIoT the {len(ld(R / 'hsj_nbaiot_s42.json')['controllable_features'])} mean and variance statistics")
chk("III-H: budgets", "0.1, 0.3 or 1.0 standard deviations", ", ".join(map(str, hj["budgets_sigma_linf"][:-1])) + f" or {hj['budgets_sigma_linf'][-1]} standard deviations")

# ------------------------------------------------------------------------------------------------ IV-F
cal = {ds: ld(R / f"cascade_{ds}.json")["calibration"] for ds in (E, C, N)}
ece = lambda ds, d: cal[ds][d]["ece"]["mean"]
three = ("xgb", "ModernBERT-base", "Qwen2.5-1.5B")
cn = [ece(ds, d) for ds in (C, N) for d in three]; ce = [ece(E, d) for d in three]
chk("IV-F: ECE CICIoT/N-BaIoT", "(expected calibration error 0.001–0.004 for XGBoost, ModernBERT and Qwen2.5-1.5B)",
    f"(expected calibration error {rng(min(cn), max(cn))} for XGBoost, ModernBERT and Qwen2.5-1.5B)")
chk("IV-F: ECE Edge", "less so on Edge-IIoTset (0.012–0.026)", f"less so on Edge-IIoTset ({rng(min(ce), max(ce))})")
dt = ld(R / "cascade_ciciot2023.json")["deferral_targets"]
chk("IV-F: deferral targets", "at deferral rates fixed in advance (1–50%)", f"at deferral rates fixed in advance ({100 * min(dt):.0f}–{100 * max(dt):.0f}%)")
qq = {q["target_deferral"]: q["macro_f1"]["mean"] for q in cas["quantile"]}
chk("IV-F: cascade at 10%", "reaches 0.820 macro-F1 on CICIoT2023 at 10% deferral", f"reaches {qq[0.1]:.3f} macro-F1 on CICIoT2023 at 10% deferral")
band = [qq[t] for t in (0.02, 0.05, 0.1)]
chk("IV-F: 2-10%", "(0.820–0.828 between 2% and 10%)", f"({rng(min(band), max(band))} between 2% and 10%)")
chk("IV-F: ModernBERT alone", "ModernBERT's accuracy (0.819)", f"ModernBERT's accuracy ({cas['stage2_only_macro_f1']['mean']:.3f})")
cq = ld(R / "cascade_ciciot2023.json")["cascades"]["xgb->Qwen2.5-1.5B"]
qq2 = {q["target_deferral"]: q["macro_f1"]["mean"] for q in cq["quantile"]}
chk("IV-F: Qwen second stage", "it reaches 0.806 (Qwen2.5-1.5B alone: 0.804)", f"it reaches {qq2[0.1]:.3f} (Qwen2.5-1.5B alone: {cq['stage2_only_macro_f1']['mean']:.3f})")

# ------------------------------------------------------------------------------------------------ III (data, serialization, protocol)
chk("Table II: Edge-IIoTset", "157,800 / 41 / 15", f"{proto['datasets'][E]['n_rows']:,} / {proto['datasets'][E]['n_features']} / {proto['datasets'][E]['classes_total']}")
chk("Table II: CICIoT2023", "1,506,018 / 45 / 34", f"{proto['datasets'][C]['n_rows']:,} / {proto['datasets'][C]['n_features']} / {proto['datasets'][C]['classes_total']}")
chk("Table II: N-BaIoT", "1,500,000 / 115 / 11", f"{proto['datasets'][N]['n_rows']:,} / {proto['datasets'][N]['n_features']} / {proto['datasets'][N]['classes_total']}")
lens = {}
for ds in (E, C, N):
    f = sorted(glob.glob(str(R / f"detect_{ds}_Qwen2.5-1.5B_s42.json")))[0]; lens[ds] = ld(f)["len_stats"]
bl = {ds: ld(R / f"detect_{ds}_ModernBERT-base_s42.json")["max_len"] for ds in (E, C, N)}
chk("III-D: Qwen L", "L = 380, 405 and 1,727", "L = {}, {} and {}".format(*[thou(lens[d]["max_len"]) for d in (E, C, N)]))
chk("III-D: medians", "355, 348 and 1,524 tokens", "{}, {} and {} tokens".format(*[thou(lens[d]["p50"]) for d in (E, C, N)]))
chk("III-D: 99th percentiles", "(99th percentiles 364, 389 and 1,711)", "(99th percentiles {}, {} and {})".format(*[thou(int(lens[d]["p99"])) for d in (E, C, N)]))
tru = [lens[d]["trunc_rate"] for d in (E, C, N)]
chk("III-D: truncation", "affects 0.03%, 0% and 0.9% of the records", "affects {:.2f}%, {:.0f}% and {:.1f}% of the records".format(*[100 * x for x in tru]))
chk("III-D: ModernBERT L", "gives L = 481, 383 and 1,680", "gives L = {}, {} and {}".format(*[thou(bl[d]) for d in (E, C, N)]))
chk("III-D: length sample", "token count of 3,000 training records", f"token count of {lens[E]['n']:,} training records")

# ------------------------------------------------------------------------------------------------ methods vs code
code = {n: open(S / n, encoding="utf-8").read() for n in ("quell_v5.py", "31_v5_classic.py", "32_v5_detect.py", "35_v5_robustness.py",
                                                         "36_v5_hsj.py", "50_v5_jetson_llm.py", "50_v5_jetson_small.py", "v5_jetson_power.py")}
def has(name, pat):
    return bool(re.search(pat, code[name]))
chk("III-E/I: seeds (42, 1, 2, 3, 4 in quell_v5.SEEDS)", "is trained with five seeds", "is trained with five seeds" if has("quell_v5.py", r"SEEDS = \[42, 1, 2, 3, 4\]") else "?")
chk("III-E: training cap", "at most 2,000 records per class", "at most 2,000 records per class" if has("quell_v5.py", r"TRAIN_CAP = 2000") else "?")
chk("III-E: epochs", "two epochs", "two epochs" if has("quell_v5.py", r"EPOCHS = 2\b") else "?")
chk("III-D: length rule", "plus 16, capped at 2,048", "plus 16, capped at 2,048" if has("quell_v5.py", r"percentile\(L, 99\)\) \+ 16") and has("quell_v5.py", r"MAXLEN_CAP = 2048") else "?")
chk("III-E: random forest", "random forest (300 trees, balanced class weights)",
    "random forest (300 trees, balanced class weights)" if has("31_v5_classic.py", r'RandomForestClassifier\(n_estimators=300.*class_weight="balanced"') else "?")
chk("III-E: XGBoost", "XGBoost (300 trees, maximum depth 8, histogram tree method)",
    "XGBoost (300 trees, maximum depth 8, histogram tree method)" if has("31_v5_classic.py", r'XGBClassifier\(n_estimators=300, max_depth=8.*tree_method="hist"') else "?")
chk("III-E: MLP", "two hidden layers of 256 and 128 ReLU units, Adam, batch 256, learning rate 10⁻³, early stopping on a 10% validation split",
    "two hidden layers of 256 and 128 ReLU units, Adam, batch 256, learning rate 10⁻³, early stopping on a 10% validation split"
    if has("31_v5_classic.py", r'StandardScaler\(\), MLPClassifier\(hidden_layer_sizes=\(256, 128\), activation="relu"') and
       has("31_v5_classic.py", r'solver="adam", batch_size=256, learning_rate_init=1e-3') and
       has("31_v5_classic.py", r"early_stopping=True, validation_fraction=0\.1") else "?")
chk("III-E: QLoRA", "(NF4, double quantization, bfloat16 compute) with rank 16, α = 32, dropout 0.05, adapters on the query and value projections (q_proj, v_proj)",
    "(NF4, double quantization, bfloat16 compute) with rank 16, α = 32, dropout 0.05, adapters on the query and value projections (q_proj, v_proj)"
    if has("32_v5_detect.py", r'bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch\.bfloat16') and has("32_v5_detect.py", r"bnb_4bit_use_double_quant=True")
       and has("32_v5_detect.py", r'r=16, lora_alpha=32, lora_dropout=0\.05') and has("32_v5_detect.py", r'target_modules=\["q_proj", "v_proj"\]') else "?")
chk("III-E: decoder learning rate and batch", "learning rate 2×10⁻⁴ and an effective batch of 16",
    "learning rate 2×10⁻⁴ and an effective batch of 16" if has("32_v5_detect.py", r"lr, bs, ga = 2e-4, 2, 8") else "?")
chk("III-E: ModernBERT", "with learning rate 5×10⁻⁵ and the same effective batch", "with learning rate 5×10⁻⁵ and the same effective batch" if has("32_v5_detect.py", r"lr, bs, ga = 5e-5, 8, 2") else "?")
chk("III-E: trainable head", "a trainable classification head", "a trainable classification head" if has("32_v5_detect.py", r'modules_to_save=\["score"\]') else "?")
chk("III-H: noise sigma", "in units of each feature's training standard deviation", "in units of each feature's training standard deviation"
    if "std of each numeric feature over train_s42" in rj["noise_spec"]["sigma"] else "?")
chk("III-H/Eq. 7: evasion noise", "N = 20 uniform perturbations of magnitude 0.3σ",
    "N = 20 uniform perturbations of magnitude 0.3σ" if spec["noise"] == "uniform" and spec["tries"] == 20 and spec["eps"] == 0.3 and spec["n_attack_records"] == 800 else "?")
chk("III-H: exclusion", "records already classified as benign before perturbation are excluded",
    "records already classified as benign before perturbation are excluded" if "excluded" in spec["exclusion"] else "?")
rp = ld(R / "robustness_ciciot2023_s42.json")["noise_spec"]
chk("III-H: Gaussian noise", "Gaussian noise of magnitude ε", "Gaussian noise of magnitude ε" if rp["kind"] == "gaussian" and "N(0,1)" in rp["formula"] else "?")
chk("Table VIII note: caps", "(up to 5,000 each per fold)", "(up to 5,000 each per fold)" if "capped at 5000" in gen[C]["protocol"]["eval_rows"] else "?")
jl = code["50_v5_jetson_llm.py"]
chk("III-G: on-device accuracy rows", "1,000 of the 3,002 Edge-IIoTset device records (every third record",
    f"{q15['n']:,} of the {proto['datasets'][E]['n_device']:,} Edge-IIoTset device records (every third record")
chk("III-G: cost rows", "on 300 device records per dataset", f"on {ld(J / 'llm_edge_iiotset_qwen15_q8_0_len-ciciot2023_c1.json')['n']} device records per dataset")
pb = [onnx(ds, d)["power_batch1"]["n_samples"] for ds in sm for d in ("rf", "xgb", "mlp")]
chk("III-G: about 100 power samples", "averaged over about 100 power samples", f"averaged over about {round(np.median(pb), -2):.0f} power samples")
clk = open(J / "clocks.txt", encoding="utf-8", errors="ignore").read()
chk("III-G: power mode", "(MAXN_SUPER)", "(MAXN_SUPER)" if "MAXN_SUPER" in clk else "?")
chk("III-G: llama.cpp commit", "CUDA build of the commit used for the conversion", "CUDA build of the commit used for the conversion"
    if q15["llama_cpp_commit_export"].startswith("4413a19") else "?")
chk("III-G: ORT versions", "ONNX Runtime 1.23.2 on the device's CPU (six threads)", "ONNX Runtime 1.23.2 on the device's CPU (six threads)"
    if "1.23.2" in json.dumps(sm[E]) else "?")
chk("III-G: onnxruntime-gpu", "onnxruntime-gpu 1.24.0", "onnxruntime-gpu 1.24.0" if "1.24.0" in json.dumps(gp[E]) else "?")

cpu = re.findall(r"cpu\d:.*?MaxFreq=(\d+)", clk); gpu = re.search(r"GPU MinFreq=\d+ MaxFreq=(\d+)", clk); emc = re.search(r"EMC .*?CurrentFreq=(\d+)", clk)
chk("III-G: pinned clocks", "(CPU 1.73 GHz, GPU 1.02 GHz, memory 3.2 GHz)",
    f"(CPU {int(cpu[0]) / 1e6:.2f} GHz, GPU {int(gpu[1]) / 1e9:.2f} GHz, memory {int(emc[1]) / 1e9:.1f} GHz)" if len(set(cpu)) == 1 else "?")
tot = re.search(r"RAM \d+/(\d+)MB", open(J / "tegra_watch.log", errors="ignore").readline())
chk("III-G: visible memory", "7.4 GiB visible to the operating system", f"{int(tot[1]) / 1024:.1f} GiB visible to the operating system")
chk("III-G: batch-1 timing", "at least 500 single-record calls and at least 10 s",
    "at least 500 single-record calls and at least 10 s" if has("50_v5_jetson_small.py", r'"--n1", type=int, default=500') and has("50_v5_jetson_small.py", r"MIN_S = 10\.0") else "?")
run_sh = open(S / "50_v5_jetson_run.sh", encoding="utf-8").read()
chk("III-G/Table VI note: N-BaIoT prefill", "in 512-token chunks", "in 512-token chunks" if re.search(r'complete\)', open(J / "run4.log", errors="ignore").read() + open(J / "run.log", errors="ignore").read()) and "ubatch 512, slots 1, complete" in (open(J / "run.log", errors="ignore").read() + open(J / "run4.log", errors="ignore").read()) else "?")
chk("III-G: prompt cache disabled", "with the server's host-memory prompt cache disabled", "with the server's host-memory prompt cache disabled" if '--cache-ram 0' in run_sh else "?")
chk("IV-C: within 0.02", "with macro-F1 within 0.02 of the FP16 classifier", "with macro-F1 within 0.02 of the FP16 classifier"
    if abs(d8["metrics"]["macro_f1_all"] - d8["fp16_merged_on_same_rows"]["macro_f1_all"]) <= 0.02 else "?")
chk("V-D: ONNX parity on the device", "(identical except the CICIoT2023 random forest, 0.808 vs. 0.809)",
    f"(identical except the CICIoT2023 random forest, {sm[C]['classic']['rf']['onnx_cpu']['macro_f1']:.3f} vs. {sm[C]['classic']['rf']['workstation_onnx_macro_f1']:.3f})")
diffs = [(d, ds, sm[ds]["classic"][d]["onnx_cpu"]["macro_f1"], sm[ds]["classic"][d]["workstation_onnx_macro_f1"]) for ds in sm for d in ("rf", "xgb", "mlp")]
chk("V-D: other exported models identical", "identical except the CICIoT2023 random forest",
    "identical except the CICIoT2023 random forest" if all(abs(a - b) < 0.0006 for d, ds, a, b in diffs if not (d == "rf" and ds == C)) else str(diffs))
gg = [dev[(m, f)]["agreement_with_fp16_merged"] for m in ("qwen15", "qwen05") for f in ("f16", "q8_0") if dev[(m, f)]]
g4 = [dev[(m, "q4_k_m")]["agreement_with_fp16_merged"] for m in ("qwen15", "qwen05")]
chk("V-D: GGUF agreement", "on 91.5–100% of the records at F16 and Q8_0 and on 84–86% at Q4_K_M",
    f"on {100 * min(gg):.1f}–{100 * max(gg):.0f}% of the records at F16 and Q8_0 and on {100 * min(g4):.0f}–{100 * max(g4):.0f}% at Q4_K_M")
v3 = ld(ROOT / "results" / "llm_report.json"); v3f = ld(ROOT / "results" / "llm_report_fullctx.json")
chk("V-C pitfall (i): truncation", "rose from 0.571 to 0.833", f"rose from {v3[C]['Qwen/Qwen2.5-1.5B']['macro_f1']:.3f} to {v3f[C]['Qwen/Qwen2.5-1.5B']['macro_f1']:.3f}")
pm = ld(ROOT / "results" / "v4" / "quant_retention_edge_iiotset_Qwen2.5-1.5B_s42_noid_plainmerge.json")["precisions"]
chk("V-C pitfall (iv): QLoRA export", "lowered macro-F1 from 0.890 to 0.821", f"lowered macro-F1 from {pm['nf4']['macro_f1_all']:.3f} to {pm['fp16']['macro_f1_all']:.3f}")
strict = [mean(E, m) for m in ("RF", "XGB")]; noid = [mean(EN, m) for m in ("RF", "XGB")]
chk("V-C pitfall (ii): identifier shortcut", "raise them from 0.74–0.75 to 0.88–0.90 macro-F1",
    f"raise them from {rng(min(strict), max(strict), f2)} to {rng(min(noid), max(noid), f2)} macro-F1")
chk("V-C pitfall (iii): serialization shift", "is 0.25 instead of 0.02", f"is {f2(nf(E, 'qwen15'))} instead of {f2(rob[E]['qwen15']['noise_unconstrained']['macro_f1'][1])}")
chk("V-D: internal validity", "raise the tree ensembles' macro-F1 by about 0.15",
    f"raise the tree ensembles' macro-F1 by about {np.mean([noid[0] - strict[0], noid[1] - strict[1]]):.2f}")
chk("V-D: rare-class training records", "whose rare classes have only 21–121 training records", f"whose rare classes have only {min(tr)}–{max(tr)} training records")
md = {ds: cs[ds]["full"]["eval_sample"]["tokens"]["p50"] for ds in cs}
chk("V-D: prompt medians", "(median 355 tokens) are about as long as CICIoT2023's (348) and about four times shorter than N-BaIoT's (1,524)",
    f"(median {md[E]:.0f} tokens) are about as long as CICIoT2023's ({lens[C]['p50']:.0f}) and about {'four' if round(lens[N]['p50'] / md[E]) == 4 else '?'} times shorter than N-BaIoT's ({thou(lens[N]['p50'])})")
feats = proto["datasets"][E]["features"]
named = ["ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "frame.time", "udp.stream", "tcp.seq", "tcp.ack",
         "tcp.ack_raw", "tcp.checksum"]
src = code["quell_v5.py"]
chk("III-C: removed fields absent from the 41 features", "the remaining 41 features",
    f"the remaining {len(feats)} features" if not any(f in feats for f in named) and all(f in src for f in named[5:]) else "?")
hj_f = ", ".join(hj["controllable_features"])
chk("III-H: Edge-IIoTset controllable fields", "(tcp.len, icmp.checksum, icmp.seq_le, http.content_length, udp.time_delta, mqtt.len, mqtt.topic_len, mbtcp.len, mbtcp.trans_id)",
    f"({hj_f})")
ex = cs[E]["full"]["example"]
chk("III-D: serialization template", "“Network traffic flow. f1=v1, f2=v2, ... . Attack type:”",
    "“Network traffic flow. f1=v1, f2=v2, ... . Attack type:”" if ex.startswith("Network traffic flow. ") and ex.endswith(" . Attack type:") else "?")
for frag in ("arp.opcode=0.0, arp.hw.size=0.0,", "tcp.connection.synack=1.0, tcp.flags=18.0, tcp.flags.ack=1.0, tcp.len=0.0,", "mbtcp.unit_id=0.0 . Attack type:"):
    chk("III-D: serialized example", frag, frag if frag in ex else "?")
# Table XI (rounded summaries of the values checked above)
chk("Table XI: clean Edge", "All 0.73–0.75; accuracy bound 0.779 (57% of records share features across classes)",
    f"All {rng(min(em), max(em), f2)}; accuracy bound {float(m41[5]):.3f} ({100 * int(m41[1]) / int(m41[2]):.0f}% of records share features across classes)")
chk("Table XI: clean CICIoT", "ModernBERT 0.82, Qwen 0.80 vs XGB 0.77; equal without 7 classes with 36 test records",
    f"ModernBERT {mean(C, 'ModernBERT-base'):.2f}, Qwen {mean(C, 'Qwen2.5-1.5B'):.2f} vs XGB {mean(C, 'XGB'):.2f}; equal without {len(RARE)} classes with {sum(te)} test records")
chk("Table XI: clean N-BaIoT", "0.993–0.996 for XGB, RF, ModernBERT, Qwen (MLP 0.86)", f"{rng(min(nb[:4]), max(nb[:4]))} for XGB, RF, ModernBERT, Qwen (MLP {mean(N, 'MLP'):.2f})")
chk("Table XI: seed stability", "s.d. XGB 0.002/0.005 vs Qwen 0.004/0.016 (Edge/CICIoT)",
    f"s.d. XGB {sd(E, 'XGB'):.3f}/{sd(C, 'XGB'):.3f} vs Qwen {sd(E, 'Qwen2.5-1.5B'):.3f}/{sd(C, 'Qwen2.5-1.5B'):.3f} (Edge/CICIoT)")
chk("Table XI: generalization", "AUROC CICIoT: ModernBERT 0.96, RF 0.95, XGB 0.94; N-BaIoT mirai: RF/XGB/Qwen 1.00, ModernBERT 0.88",
    f"AUROC CICIoT: ModernBERT {am('modernbert'):.2f}, RF {am('rf'):.2f}, XGB {am('xgb'):.2f}; N-BaIoT mirai: RF/XGB/Qwen "
    f"{'/'.join(sorted({f2(au('mirai', d)) for d in ('rf', 'xgb', 'qwen15')}))}, ModernBERT {f2(au('mirai', 'modernbert'))}")
chk("Table XI: random noise", "ε = 0.1 (format), Edge: RF 0.51, XGB 0.46 vs ModernBERT 0.35, Qwen 0.25",
    f"ε = 0.1 (format), Edge: RF {f2(nf(E, 'rf'))}, XGB {f2(nf(E, 'xgb'))} vs ModernBERT {f2(nf(E, 'modernbert'))}, Qwen {f2(nf(E, 'qwen15'))}")
chk("Table XI: random search", "Qwen 11% / 17% vs ≤ 1% for all others", f"Qwen {100 * ev(E, 'qwen15'):.0f}% / {100 * ev(C, 'qwen15'):.0f}% vs ≤ 1% for all others")
r0 = lambda ds, d: f"{100 * full(ds, d)['success']['1.0']['rate']:.0f}%"
chk("Table XI: constrained evasion", "Edge: Qwen 10/100, others 0; CICIoT/N-BaIoT: XGB 46%/93%, RF 7%/35%; ModernBERT 0/99 (CICIoT)",
    f"Edge: Qwen {small(E, 'qwen15')['success']['1.0']['k']}/{small(E, 'qwen15')['n_attacked']}, others 0; CICIoT/N-BaIoT: XGB {r0(C, 'xgb')}/{r0(N, 'xgb')}, "
    f"RF {r0(C, 'rf')}/{r0(N, 'rf')}; ModernBERT {mb['success']['1.0']['k']}/{mb['n_attacked']} (CICIoT)")
chk("Table XI: quantization", "FP16 = NF4 (99.99% agreement); LLM.int8() changes 9% of predictions",
    f"FP16 = NF4 ({100 * qt['agreement_with_nf4']['fp16']:.2f}% agreement); LLM.int8() changes {100 * (1 - qt['agreement_with_nf4']['int8']):.0f}% of predictions")
chk("Table XI: on-device cost", "Qwen 1.5B Q8_0 240 ms / 2.7 J vs XGB 0.06 ms / 0.3 mJ per record (Edge)",
    f"Qwen 1.5B Q8_0 {q15['latency_ms']['mean']:.0f} ms / {q15['energy_per_record']['energy_net_mj'] / 1000:.1f} J vs XGB {x_lat:.2f} ms / {x_e:.1f} mJ per record (Edge)")
chk("Table XI: cascade", "XGB → ModernBERT, 10% deferred: 0.820 vs 0.819 (CICIoT)", f"XGB → ModernBERT, 10% deferred: {qq[0.1]:.3f} vs {cas['stage2_only_macro_f1']['mean']:.3f} (CICIoT)")


# ------------------------------------------------------------------------------------------------ report
def manuscript_text(p):
    p = Path(p)
    if p.suffix == ".docx":
        x = zipfile.ZipFile(p).read("word/document.xml").decode("utf-8")
        x = re.sub(r"<w:del\b.*?</w:del>", "", x, flags=re.S)
        x = re.sub(r"<m:oMath>.*?</m:oMath>", " ", x, flags=re.S)
        x = x.replace("<w:br/>", " ")
        paras = [html.unescape(re.sub(r"<[^>]+>", "", q)) for q in re.findall(r"<w:p[ >].*?</w:p>", x, flags=re.S)]
        return "\n".join(paras)
    return open(p, encoding="utf-8").read()


def main():
    ms_text = None
    if "--manuscript" in sys.argv:
        ms_text = manuscript_text(sys.argv[sys.argv.index("--manuscript") + 1])
    bad = 0
    for where, printed, value in CHECKS:
        ok = printed == value
        found = None if ms_text is None else (printed in ms_text)
        if not ok or found is False:
            bad += 1
            print(f"FAIL  {where}\n      printed : {printed}\n      computed: {value}" + ("" if found is not False else "\n      (printed string not found in the manuscript)"))
    print(f"{len(CHECKS) - bad} of {len(CHECKS)} checks passed" + ("" if ms_text is None else " (values and manuscript text)"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
