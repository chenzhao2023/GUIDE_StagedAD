"""Generate the Latin hypercube design matrix for the UDD hyperparameter sensitivity study.

Writes one row per configuration to lhs_design.csv; run_gridsearch_udd.sh reads that
file and trains each configuration on 3 datasets x 5 folds.

Why a Latin hypercube instead of a grid: there are 13 candidate axes here, so a full
factorial is ~420k combinations. In high dimensions a grid spends most of its budget
re-measuring axes that turn out not to matter, while a Latin hypercube stratifies every
axis marginally — each axis gets samples spanning its whole range regardless of how many
configurations you can afford (Bergstra & Bengio, 2012). It also lets a single surrogate
model estimate the importance of all 13 axes at once, which a staged grid cannot.

The design is written to disk (rather than re-sampled at run time) so the study is
reproducible and so the analysis notebook knows the full intended design even if only a
prefix of it has finished training.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

# Axis order is fixed: it determines which Latin hypercube column drives which
# hyperparameter, so changing it changes the design for a given seed.
ORDINAL_AXES = {
    "dim": [16, 32, 64, 128],           # must stay divisible by heads=4
    "depth": [1, 2, 3],
    "num_tokens": [1, 2, 4, 8, 16],
    "batch_size": [16, 32, 64],
    "lambda_epochs": [5, 10, 25, 50, 100],
    "cvae_latent_dim": [32, 64, 128],
}

# (low, high, log_scale). Log scale for anything spanning orders of magnitude, so the
# samples are spread evenly in the space the parameter actually acts on.
CONTINUOUS_AXES = {
    "lr": (1e-5, 5e-4, True),
    "weight_decay": (1e-6, 1e-3, True),
    "dropout": (0.0, 0.5, False),
    "cvae_weight": (0.01, 1.0, True),
    "cvae_beta": (0.1, 5.0, True),
    # Lower bound is exactly 0, which switches the decoupling loss off entirely. That
    # term is the implementation of the front-door mediator idea in the proposal, so
    # sampling down to 0 gives the ablation for free rather than as a separate arm.
    "cvae_gamma": (0.0, 1.0, False),
    "cvae_joint_drop_prob": (0.1, 0.5, False),
}

AXIS_ORDER = list(ORDINAL_AXES) + list(CONTINUOUS_AXES)


def build_design(n_configs, seed):
    sample = qmc.LatinHypercube(d=len(AXIS_ORDER), seed=seed).random(n=n_configs)

    rows = []
    for config_id in range(n_configs):
        unit = sample[config_id]
        row = {"config_id": config_id}

        for axis_idx, (name, levels) in enumerate(ORDINAL_AXES.items()):
            # floor(u * k) maps [0,1) onto level indices with equal width per level.
            level_idx = min(int(unit[axis_idx] * len(levels)), len(levels) - 1)
            row[name] = levels[level_idx]

        offset = len(ORDINAL_AXES)
        for axis_idx, (name, (low, high, log_scale)) in enumerate(CONTINUOUS_AXES.items()):
            u = unit[offset + axis_idx]
            if log_scale:
                value = math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
                value = float(f"{value:.6g}")
            else:
                value = round(low + u * (high - low), 4)
            row[name] = value

        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_configs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=P.LHS_DESIGN,
    )
    args = parser.parse_args()

    rows = build_design(args.n_configs, args.seed)

    # heads=4 is fixed in the runner, and Global_Attention requires dim % heads == 0.
    bad_dims = sorted({r["dim"] for r in rows if r["dim"] % 4 != 0})
    assert not bad_dims, f"dim values not divisible by heads=4: {bad_dims}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", *AXIS_ORDER])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} configurations to {args.output}")
    print(f"Axes ({len(AXIS_ORDER)}): {', '.join(AXIS_ORDER)}")
    print()
    print("Marginal coverage per axis:")
    for name in ORDINAL_AXES:
        counts = {}
        for r in rows:
            counts[r[name]] = counts.get(r[name], 0) + 1
        spread = " ".join(f"{lvl}:{counts.get(lvl, 0)}" for lvl in ORDINAL_AXES[name])
        print(f"  {name:22s} {spread}")
    for name in CONTINUOUS_AXES:
        values = np.array([r[name] for r in rows])
        print(f"  {name:22s} min={values.min():.6g} max={values.max():.6g} median={np.median(values):.6g}")


if __name__ == "__main__":
    main()
