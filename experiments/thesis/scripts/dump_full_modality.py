"""Clean full-modality accuracy for every combination, on validation AND test.

Two things made this necessary.

First, `always_full` in control_baselines.csv is not the clean full-modality number: it is read
off a run with the auditor enabled, so roughly 40% of the acquired MRI and PET had already been
replaced by CAVE reconstructions before the prediction was taken. Comparing that against
baselines that receive real measurements understates the backbone by about 0.017.

Second, the tk1 checkpoints store no results.json, so their validation accuracy cannot simply
be read back. Recomputing both splits here keeps the two families on one definition.

audit_mode="none" with the gate fully open sends every subject through all three stages using
real measurements — verified bit-identical to the v7joint checkpoints' own stored test accuracy
on all 15 folds where that file exists.
"""

import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "/app/training_framework/final_flow")
import full_pipeline as fp
from run_sweep_2d import FAMILIES, DATASETS, LABEL_MODES, FOLDS, RESULTS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = []

combos = [(f, d, lm, k) for f in FAMILIES for d in DATASETS
          for lm in LABEL_MODES for k in FOLDS]

for i, (family, dataset, label_mode, fold) in enumerate(combos, 1):
    C = fp.load_components(family, dataset, label_mode, fold, device, gate_version="v2")
    n_classes = len(C["class_ids"])
    row = {"family": family, "dataset": dataset, "label_mode": label_mode, "fold": fold}
    for split in ("val", "test"):
        recs = fp.run_pipeline(C, 0.0, device, split=split, audit_mode="none")
        s = fp.summarise(recs, n_classes)
        # auc and brier were missing from the first version of this file, which made it
        # impossible to ask whether UDD's standing changes under a ranking metric.
        for key in ("accuracy", "macro_f1", "weighted_f1", "auc", "ece", "brier"):
            row[f"{split}_{key}"] = s[key]
        row[f"{split}_n"] = s["n_samples"]
    rows.append(row)
    if i % 20 == 0:
        print(f"[{i}/{len(combos)}]", flush=True)

df = pd.DataFrame(rows)
df["val_minus_test"] = df["val_accuracy"] - df["test_accuracy"]
out = RESULTS / "full_modality.csv"
df.to_csv(out, index=False)
print(f"\nWrote {len(df)} rows to {out}")
print(df.groupby("family")[["val_accuracy", "test_accuracy", "val_minus_test"]].mean().round(4))
