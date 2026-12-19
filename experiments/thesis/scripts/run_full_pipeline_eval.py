"""Evaluate the stepwise decision loop over every (family, dataset, task, fold).

Writes five CSVs into final_flow/results/. Nothing is trained here — all components are
frozen, so this is pure inference and can be re-run freely.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/app/training_framework/final_flow")
import full_pipeline as fp

FLOW = Path("/app/training_framework/final_flow")
RESULTS = FLOW / "results"

FAMILIES = ["tk1", "v7joint"]
DATASETS = ["adni", "oasis", "aibl"]
LABEL_MODES = ["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"]
FOLDS = [0, 1, 2, 3, 4]

# The gate outputs sigmoid(w*u + b); sweeping the decision threshold across (0, 1) traces the
# whole cost/accuracy curve, with the endpoints degenerating to always-full and always-clinical.
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MAIN_THRESHOLD = 0.5

# Each ablation isolates one component of the loop.
ABLATIONS = {
    "full": dict(use_auditor=True, use_cave=True),
    "no_auditor": dict(use_auditor=False, use_cave=True),
    "no_cave": dict(use_auditor=True, use_cave=False),
    "gates_only": dict(use_auditor=False, use_cave=False),
}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Completeness check first — a missing component must be reported, never silently skipped.
    combos, missing = [], []
    for family in FAMILIES:
        for dataset in DATASETS:
            for label_mode in LABEL_MODES:
                for fold in FOLDS:
                    paths = fp.component_paths(family, dataset, label_mode, fold)
                    absent = [k for k, p in paths.items() if not p.exists()]
                    if absent:
                        missing.append((family, dataset, label_mode, fold, absent))
                    else:
                        combos.append((family, dataset, label_mode, fold))

    expected = len(FAMILIES) * len(DATASETS) * len(LABEL_MODES) * len(FOLDS)
    print(f"Complete combinations: {len(combos)} / {expected}")
    if missing:
        print(f"INCOMPLETE ({len(missing)}):")
        for m in missing[:20]:
            print("  ", m)
    print(f"Device: {device}\n", flush=True)

    record_rows, summary_rows, sweep_rows, ablation_rows, control_rows = [], [], [], [], []

    for i, (family, dataset, label_mode, fold) in enumerate(combos, 1):
        tag = f"{family}/{dataset}/{label_mode}/fold{fold}"
        try:
            components = fp.load_components(family, dataset, label_mode, fold, device)
        except Exception as exc:
            print(f"[{i}/{len(combos)}] {tag}: FAILED — {exc}", flush=True)
            continue

        n_classes = len(components["class_ids"])
        key = dict(family=family, dataset=dataset, label_mode=label_mode, fold=fold)

        # Main configuration: full loop at the default threshold.
        records = fp.run_pipeline(components, MAIN_THRESHOLD, device, **ABLATIONS["full"])
        summary_rows.append({**key, **fp.summarise(records, n_classes)})
        control_rows.append({**key, **fp.control_baselines(records, n_classes)})
        for r in records:
            record_rows.append({**key, **{k: v for k, v in r.items() if k != "prob"}})

        # Threshold sweep — the cost/accuracy curve.
        for threshold in THRESHOLDS:
            swept = fp.run_pipeline(components, threshold, device, **ABLATIONS["full"])
            stats = fp.summarise(swept, n_classes)
            sweep_rows.append({**key, "threshold": threshold,
                               **{k: stats[k] for k in
                                  ("accuracy", "weighted_f1", "macro_f1", "ece",
                                   "mri_usage", "pet_usage", "mean_modalities",
                                   "stop_clinical", "stop_clinical+MRI",
                                   "stop_clinical+MRI+PET", "majority_baseline")}})

        # Ablations at the default threshold.
        for name, flags in ABLATIONS.items():
            ablated = records if name == "full" else fp.run_pipeline(
                components, MAIN_THRESHOLD, device, **flags)
            stats = fp.summarise(ablated, n_classes)
            ablation_rows.append({**key, "ablation": name,
                                  **{k: stats[k] for k in
                                     ("accuracy", "macro_f1", "ece", "mri_usage", "pet_usage",
                                      "mri_audit_conflict_rate", "pet_audit_conflict_rate")}})

        s = summary_rows[-1]
        print(f"[{i}/{len(combos)}] {tag}: acc={s['accuracy']:.4f} "
              f"(majority {s['majority_baseline']:.4f})  "
              f"MRI {s['mri_usage']:.0%} PET {s['pet_usage']:.0%}", flush=True)

    pd.DataFrame(record_rows).to_csv(RESULTS / "pipeline_records.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS / "pipeline_summary.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(RESULTS / "threshold_sweep.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(RESULTS / "ablation.csv", index=False)
    pd.DataFrame(control_rows).to_csv(RESULTS / "control_baselines.csv", index=False)

    usage = (pd.DataFrame(summary_rows)
             .groupby(["family", "dataset", "label_mode"])
             [["stop_clinical", "stop_clinical+MRI", "stop_clinical+MRI+PET",
               "mri_usage", "pet_usage", "accuracy", "majority_baseline"]]
             .mean().round(4).reset_index())
    usage.to_csv(RESULTS / "modality_usage.csv", index=False)

    print(f"\nWrote {len(record_rows)} sample records, {len(summary_rows)} combinations")
    for name in ("pipeline_records", "pipeline_summary", "threshold_sweep",
                 "ablation", "control_baselines", "modality_usage"):
        print(f"  {RESULTS / (name + '.csv')}")


if __name__ == "__main__":
    main()
