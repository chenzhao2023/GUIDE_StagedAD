"""MRI-free PET version (four cohorts) of make_gate_curves.py. Section 4.3 figure: accuracy against acquisition cost of the EviGate gates.

One panel per cohort x task. x = mean number of measured modalities per subject, y = test
accuracy, both averaged over the five folds at each gate quantile eta. The gate curve (blue)
and random_matched (gray, same stop-stage distribution with subjects chosen at random) share
their endpoints by construction: eta = 1 is clinical only (+ CVAE), eta = 0 is all measured.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC = str(P.RUNS / "mrifree_pet/results/gate_sweep_cave_fill_noauditor_mrifree.csv")
OUT = (P.FIGURES / "gate_curves_mrifree")
DATASETS = [("adni", "ADNI"), ("aibl", "AIBL"), ("nacc", "NACC"), ("oasis", "OASIS")]
TASKS = [("Binary_AD", "AD/CN"), ("Binary_MCI", "MCI/CN"), ("Multiclass", "3-class")]
BLUE, GRAY, INK, MUTED = "#2a78d6", "#8a8a86", "#1f2a30", "#6b6b68"
MAJORITY = {("oasis", "Binary_MCI"): (406 / 456, "always CN")}


def main():
    g = pd.read_csv(SRC)
    m = g.groupby(["dataset", "label_mode", "gate_quantile"])[
        ["accuracy", "random_matched", "mean_modalities"]].mean().reset_index()

    plt.rcParams.update({"font.family": "serif", "font.size": 5.5})
    fig, axes = plt.subplots(len(DATASETS), 3, figsize=(3.5, 5.0), sharex=True)
    for r, (d, D) in enumerate(DATASETS):
        for c, (t, T) in enumerate(TASKS):
            ax = axes[r, c]
            x = m[(m.dataset == d) & (m.label_mode == t)].sort_values("mean_modalities")
            ax.plot(x.mean_modalities, x.accuracy, color=BLUE, lw=1.2, label="EviGate gates")
            ends = x[x.gate_quantile.isin([0.0, 1.0])]
            for xx, yy in zip(ends.mean_modalities, ends.accuracy):
                ax.plot(xx, yy, "o", ms=2.8, color=BLUE, mec="white", mew=0.6, zorder=5)
            if (d, t) in MAJORITY:
                v, lab = MAJORITY[(d, t)]
                ax.axhline(v, color=MUTED, lw=0.7, ls=":")
                ax.text(2.95, v - 0.0005, lab, fontsize=4.8, color=MUTED, va="top", ha="right")  # right end: the curve is lower there
            ax.set_xlim(0.95, 3.05)
            ax.set_xticks([1, 2, 3])
            ax.grid(axis="y", color="#e6e5e1", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#b5b4af")
            ax.tick_params(colors=INK, length=1.5, pad=1.5, labelsize=5)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            if r == 0:
                ax.set_title(T, fontsize=6.5, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(D, fontsize=6.5, fontweight="bold", labelpad=2)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.06, top=0.96, hspace=0.2, wspace=0.42)
    fig.text(0.575, 0.012, "Measured modalities per subject", ha="center", fontsize=6)
    fig.text(0.012, 0.49, "Test accuracy", va="center", rotation=90, fontsize=6)
    for ext in ("pdf", "png"):
        # png next to the LaTeX sources, pdf in figures/pdf/
        fig.savefig(OUT.with_suffix(".png") if ext == "png" else OUT.parent / "pdf" / f"{OUT.name}.pdf", dpi=300)
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
