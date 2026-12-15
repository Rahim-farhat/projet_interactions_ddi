"""Comparison figure for the Phase 2 report (PNG, light surface)."""
import pandas as pd, matplotlib
import common as C
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

df = pd.read_csv(f"{C.TABLES}/04_comparaison_modeles.csv")
order = ["Majority class", "Identity probe", "LightGBM", "SymDDI-Net (DL, proposed)", "Ensemble LightGBM + SymDDI-Net"]
order = [m for m in order if m in set(df.model)]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"random": "#257de0", "cold": "#f47230"}
NAME = {"random": "Random split", "cold": "New-drugs split"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT})
panels = [("macroF1", "Macro-F1 on the test set (default decision)"),
          ("safe_prec_major", "Precision on 'major' at the safety threshold\n(threshold set on validation for recall ≥ 0.80)")]
fig, axes = plt.subplots(1, 2, figsize=(13, 0.62 * len(order) + 1.8), sharey=True)
h = 0.36
for ax, (col, title) in zip(axes, panels):
    for k, split in enumerate(["random", "cold"]):
        sub = df[df.split == split].set_index("model")
        for i, m in enumerate(order):
            if m not in sub.index:
                continue
            v = sub.loc[m, col]
            yc = i + (k - 0.5) * (h + 0.04)
            ax.add_patch(FancyBboxPatch((0, yc - h / 2), max(v, 1e-3), h, boxstyle="round,pad=0,rounding_size=0.004",
                                        mutation_aspect=12, fc=COL[split], ec="white", lw=1))
            ax.text(v + 0.01, yc, f"{v:.2f}", va="center", fontsize=8.5, color=TXT)
    ax.set_xlim(0, 1.0); ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_title(title, loc="left", fontsize=10.5, color=TXT, pad=10)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order)
for lbl in axes[0].get_yticklabels():
    if "proposed" in lbl.get_text():
        lbl.set_fontweight("bold")
handles = [plt.Rectangle((0, 0), 1, 1, fc=COL[s]) for s in ["random", "cold"]]
fig.legend(handles, [NAME[s] for s in ["random", "cold"]], loc="upper left", ncol=2, frameon=False,
           bbox_to_anchor=(0.01, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{C.FIGURES}/fig_comparaison_modeles.png", dpi=170, facecolor="white")
