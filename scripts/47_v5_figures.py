#!/usr/bin/env python3
"""QUELL v5 step 47 (CPU) — Fig. 5 (unknown-attack generalization) and Fig. 6 (random-noise sensitivity) of the
second revision, drawn from results/v5/generalization_<dataset>.json and results/v5/robustness_<dataset>_s42.json.
Outputs: figures/v5/fig5_generalization.png, figures/v5/fig6_noise.png (400 dpi)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v5"
OUT = ROOT / "figures" / "v5"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left", "pdf.fonttype": 42})
DETS = ["rf", "xgb", "mlp", "modernbert", "qwen15"]
NAMES = {"rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP", "modernbert": "ModernBERT", "qwen15": "Qwen2.5-1.5B"}
COLS = {"rf": "#557085", "xgb": "#A88160", "mlp": "#4C6E4A", "modernbert": "#7A4E4E", "qwen15": "#C2185B"}
MK = {"rf": "s", "xgb": "D", "mlp": "^", "modernbert": "v", "qwen15": "o"}


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- Fig. 6: noise (format-preserving variant)
fig, axs = plt.subplots(1, 3, figsize=(5.1, 2.45), sharey=True)
for ax, (ds, title), l in zip(axs, [("edge_iiotset", "Edge-IIoTset"), ("ciciot2023", "CICIoT2023"),
                                    ("nbaiot", "N-BaIoT")], "abc"):
    r = json.load(open(RES / f"robustness_{ds}_s42.json"))
    for d in DETS:
        v = r["detectors"][d]["noise_format"]
        ax.plot(v["eps"], v["macro_f1"], marker=MK[d], ms=3.4, lw=1.9 if d == "qwen15" else 1.1, color=COLS[d],
                label=NAMES[d], zorder=3 if d == "qwen15" else 2)
    ax.set_title(title); ax.set_xticks([0, 0.5, 1.0]); ax.set_ylim(-0.03, 1.03); ax.margins(x=0.05)
    letter(ax, l, -0.22)
axs[0].set_ylabel("Macro-F1"); axs[1].set_xlabel("Noise magnitude ε (× training s.d.)")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.4)
fig.savefig(OUT / "fig6_noise.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5: AUROC per held-out family
G = {ds: json.load(open(RES / f"generalization_{ds}.json")) for ds in ("ciciot2023", "nbaiot")}
off = dict(zip(DETS, np.linspace(-0.28, 0.28, len(DETS))))
fig, (a, b) = plt.subplots(2, 1, figsize=(3.1, 3.5), gridspec_kw=dict(height_ratios=[7, 2.4]), sharex=True)
for ax, ds, title in [(a, "ciciot2023", "CICIoT2023: seven families held out"),
                      (b, "nbaiot", "N-BaIoT: each botnet held out")]:
    F = G[ds]["folds"]
    fams = sorted(F, key=lambda f: np.mean([v["auroc_unseen"] for v in F[f].values()]))
    for i, fam in enumerate(fams):
        ax.axhline(i, color="#E6E6E6", lw=0.6, zorder=0)
        for d in DETS:
            if d in F[fam]:
                ax.plot(F[fam][d]["auroc_unseen"], i + off[d], marker=MK[d], ms=4.0 if d == "qwen15" else 3.4,
                        color=COLS[d], ls="none", zorder=3 if d == "qwen15" else 2)
    ax.set_yticks(range(len(fams))); ax.set_yticklabels([f.capitalize() if f.islower() else f for f in fams])
    ax.set_ylim(-0.6, len(fams) - 0.4); ax.set_title(title)
b.set_xlabel("AUROC, held-out attack vs. benign"); b.set_xlim(0.45, 1.02); b.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
letter(a, "a", -0.34); letter(b, "b", -0.34)
fig.legend(handles=[Line2D([], [], marker=MK[d], color=COLS[d], ls="none", ms=4, label=NAMES[d]) for d in DETS],
           loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.0), columnspacing=0.6, handletextpad=0.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.8)
fig.savefig(OUT / "fig5_generalization.png"); plt.close(fig)
print("->", OUT)
