#!/usr/bin/env python3
"""QUELL v5 step 51 (CPU) — Fig. 4 of the second revision: cost–accuracy trade-off on the Jetson Orin Nano Super
(Edge-IIoTset). x: macro-F1 (Table III, five-seed mean, results/v5/tables/seed_summary.csv); y: energy per record net of
idle power, batch 1, log scale (results/v5/jetson/small_edge_iiotset*.json, llm_edge_iiotset_*_q8_0_c1.json).
Output: figures/v5/fig4_cost_accuracy.png (400 dpi, 3.1 in wide)."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "results" / "v5" / "jetson"
OUT = ROOT / "figures" / "v5"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
ld = lambda n: json.load(open(J / n))
seed = pd.read_csv(ROOT / "results" / "v5" / "tables" / "seed_summary.csv")
f1 = lambda m: float(seed[(seed.ds == "edge_iiotset") & (seed.model == m)]["mean"].iloc[0])
S, G = ld("small_edge_iiotset.json"), ld("small_edge_iiotset_gpu.json")
cl = lambda d: S["classic"][d]["onnx_cpu"]["batch1_energy"]["energy_net_mj"]
llm = lambda m: ld(f"llm_edge_iiotset_{m}_q8_0_c1.json")["energy_per_record"]["energy_net_mj"]
# (label, macro-F1, net mJ, colour, marker, filled, label position: offset in points, or (x, y) in data units with a leader)
P = [("Random forest", f1("RF"), cl("rf"), "#557085", "s", True, (5, -2)),
     ("XGBoost", f1("XGB"), cl("xgb"), "#A88160", "D", True, (5, 3)),
     ("MLP", f1("MLP"), cl("mlp"), "#4C6E4A", "^", True, (5, -3)),
     ("ModernBERT (GPU)", f1("ModernBERT-base"), G["modernbert"]["cuda"]["batch1_energy"]["energy_net_mj"],
      "#7A4E4E", "v", True, ("data", 0.7445, 330)),
     ("ModernBERT (CPU)", f1("ModernBERT-base"), S["modernbert"]["cpu"]["batch1_energy"]["energy_net_mj"],
      "#7A4E4E", "v", False, ("data", 0.7445, 9000)),
     ("Qwen2.5-0.5B Q8_0", f1("Qwen2.5-0.5B"), llm("qwen05"), "#C2185B", "o", False, ("data", 0.7445, 1000)),
     ("Qwen2.5-1.5B Q8_0", f1("Qwen2.5-1.5B"), llm("qwen15"), "#C2185B", "o", True, ("data", 0.7445, 3000))]
fig, ax = plt.subplots(figsize=(3.1, 2.4))
for lab, x, y, c, mk, filled, pos in P:
    ax.scatter([x], [y], s=26, marker=mk, color=c if filled else "white", edgecolors=c, linewidths=1.2, zorder=3)
    if pos[0] == "data":      # crowded transformer cluster: label to the right with a thin leader to the marker
        ax.annotate(lab, (x, y), xytext=pos[1:], textcoords="data", fontsize=6.5, ha="left", va="center", color="#222",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#888", shrinkA=1, shrinkB=3))
    else:
        ax.annotate(lab, (x, y), xytext=pos, textcoords="offset points", fontsize=6.5, ha="left", va="center", color="#222")
ax.set_yscale("log"); ax.set_ylim(0.03, 2e4)
ax.set_yticks([0.1, 1, 10, 100, 1000, 10000]); ax.set_yticklabels(["0.1", "1", "10", "100", "1k", "10k"])
ax.set_xlim(0.726, 0.753)
ax.set_xlabel("Macro-F1, Edge-IIoTset (Table III)")
ax.set_ylabel("Energy per record, net (mJ)")
ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
fig.savefig(OUT / "fig4_cost_accuracy.png")
print("wrote", OUT / "fig4_cost_accuracy.png", [(p[0], round(p[1], 3), round(p[2], 3)) for p in P])
