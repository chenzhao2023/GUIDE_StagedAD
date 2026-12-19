"""Section 4.1 figure: the random-search design and its outcome, one panel per hyperparameter.

Each gray dot is one of the 250 Latin-hypercube configurations, placed at its value of that
hyperparameter (x) and its test accuracy averaged over the three cohorts and five folds of
the three-class task (y). The blue line marks the value used in the paper.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = (P.RUNS / "grid_search_udd")
OUT = (P.FIGURES / "search_space")
GRAY, BLUE, INK = "#8a8a86", "#2a78d6", "#1f2a30"

# (column, label, chosen value, kind): kind is "cat" (ordinal levels) or "lin"/"log"
AXES = [
    ("dim", "Embedding dim. $d$", 64, "cat"),
    ("num_tokens", "Embeddings per modality", 1, "cat"),
    ("depth", "Layers $L$", 2, "cat"),
    ("dropout", "Dropout rate", 0.2, "lin"),
    ("batch_size", "Batch size", 32, "cat"),
    ("lr", "Learning rate", 5e-5, "log"),
    ("weight_decay", "Weight decay", 1e-5, "log"),
    ("lambda_epochs", "KL annealing epochs $T$", 50, "cat"),
    ("cvae_latent_dim", "Latent dim. $d_z$", 64, "cat"),
    ("cvae_beta", r"KL weight $\beta$", 1.0, "log"),
    ("cvae_gamma", r"Decoupling weight $\gamma$", 0.1, "lin"),
    ("cvae_weight", r"$\lambda_{\mathrm{CVAE}}$", 0.1, "log"),
    ("cvae_joint_drop_prob", r"Replacement prob. $\rho$", 0.3, "lin"),
]


def load():
    rows = []
    for f in glob.glob(str(ROOT / "cfg*_*_fold*" / "results.json")):
        m = re.search(r"cfg(\d+)_(\w+)_fold(\d)", f)
        if m is None:  # cfgpreset_* runs: the preset trained under the search protocol
            continue
        rows.append({"config_id": int(m.group(1)),
                     "test": json.loads(Path(f).read_text())["test"]["accuracy"]})
    acc = pd.DataFrame(rows).groupby("config_id").agg(test=("test", "mean"), n=("test", "size"))
    acc = acc[acc.n == 15]
    design = pd.read_csv(ROOT / "lhs_design.csv").set_index("config_id")
    return design.join(acc, how="inner")


def main():
    d = load()
    rng = np.random.default_rng(0)
    plt.rcParams.update({"font.family": "serif", "font.size": 5.5})
    fig, axes = plt.subplots(5, 3, figsize=(3.5, 4.9), sharey=True)
    for ax, (col, label, chosen, kind) in zip(axes.flat, AXES):
        if kind == "cat":
            levels = sorted(d[col].unique())
            pos = {v: i for i, v in enumerate(levels)}
            x = d[col].map(pos) + rng.uniform(-0.18, 0.18, len(d))
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([f"{v:g}" for v in levels])
            ax.set_xlim(-0.5, len(levels) - 0.5)
            cx = pos[chosen]
        else:
            x = d[col]
            cx = chosen
            if kind == "log":
                ax.set_xscale("log")
        ax.scatter(x, d.test, s=2.5, color=GRAY, alpha=0.6, linewidths=0)
        ax.axvline(cx, color=BLUE, lw=1.0)
        ax.set_title(label, fontsize=5.8, pad=2)
        ax.grid(axis="y", color="#e6e5e1", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#b5b4af")
        ax.tick_params(colors=INK, length=1.5, pad=1, labelsize=4.8)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in axes.flat[len(AXES):]:
        ax.axis("off")
    ax = axes.flat[len(AXES)]
    ax.scatter([], [], s=6, color=GRAY, label="One configuration")
    ax.plot([], [], color=BLUE, lw=1.0, label="Value used")
    ax.legend(loc="center", frameon=False, fontsize=5.5, handlelength=1.6)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.04, top=0.97, hspace=0.62, wspace=0.18)
    fig.text(0.012, 0.5, "Three-class test accuracy", va="center", rotation=90, fontsize=6)
    for ext in ("pdf", "png"):
        # png next to the LaTeX sources, pdf in figures/pdf/
        fig.savefig(OUT.with_suffix(".png") if ext == "png" else OUT.parent / "pdf" / f"{OUT.name}.pdf", dpi=300)
    print("saved", OUT.with_suffix(".png"), "configs:", len(d))


if __name__ == "__main__":
    main()
