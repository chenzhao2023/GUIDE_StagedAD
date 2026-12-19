"""Dump per-sample records for the v2 pipeline at the median gate cut.

pipeline_summary.csv reports one accuracy per combination, which cannot answer the question
the stepwise design is actually built around: is the loop stopping early on the subjects it
can already get right, and escalating the ones it cannot? That needs accuracy *within* each
stopping stage, and it needs the counterfactual — what every subject would have been
predicted at every stage, whether or not the loop took them there. Both are per-sample.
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
    cuts = fp.gate_thresholds_from_quantiles(C, device, [0.5])
    threshold = {"c2m": cuts["c2m"][0], "m2p": cuts["m2p"][0]}
    for r in fp.run_pipeline(C, threshold, device, audit_mode="auditor"):
        rows.append({"family": family, "dataset": dataset, "label_mode": label_mode,
                     "fold": fold, **{k: v for k, v in r.items() if k != "probs"}})
    if i % 20 == 0:
        print(f"[{i}/{len(combos)}]", flush=True)

df = pd.DataFrame(rows)
out = RESULTS / "pipeline_records.csv"
df.to_csv(out, index=False)
print(f"\nWrote {len(df):,} sample-level records to {out}")
print(df.groupby("stage").size().rename("subjects").to_string())
