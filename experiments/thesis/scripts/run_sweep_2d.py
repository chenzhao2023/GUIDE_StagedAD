"""Two-dimensional sweep of the decision loop's two knobs.

Both knobs were previously stuck at arbitrary operating points:
  - the acquisition gate at threshold 0.5, which for v1 gates happened to land inside the
    only narrow band where its output had any mass;
  - the SVM auditor wherever SVC.predict() put it, flagging 69% of MRI as conflicting.

Here each is cut at quantiles of its own score distribution, read from the VALIDATION split
and applied to test. That makes both axes evenly spaced by construction: cutting the gate at
quantile q lets through 1-q of subjects, so the cost axis is controlled rather than observed.

Outputs go to results/v2/ ; the v1 results in results/ and results/v1/ are left untouched.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/app/training_framework/final_flow")
import full_pipeline as fp

RESULTS = Path("/app/training_framework/final_flow/results/v2")

FAMILIES = ["tk1", "v7joint"]
DATASETS = ["adni", "oasis", "aibl"]
LABEL_MODES = ["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"]
FOLDS = [0, 1, 2, 3, 4]

# Gate quantiles: 0 lets everyone through, 1 stops everyone. The interior points are evenly
# spaced in usage, which is what the uniform-threshold sweep failed to deliver.
GATE_QUANTILES = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Auditor quantiles: fraction of acquired modalities sent to CAVE.
AUDIT_QUANTILES = [0.0, 0.25, 0.5, 0.75, 1.0]

ABLATIONS = ["auditor", "none", "always", "random"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate_version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--ablation_only", action="store_true",
                        help="Skip the 2-D sweep and only redo the four ablation arms.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS.mkdir(parents=True, exist_ok=True)

    combos, missing = [], []
    for family in FAMILIES:
        for dataset in DATASETS:
            for label_mode in LABEL_MODES:
                for fold in FOLDS:
                    paths = fp.component_paths(family, dataset, label_mode, fold,
                                               args.gate_version)
                    absent = [k for k, p in paths.items() if not p.exists()]
                    (missing if absent else combos).append(
                        (family, dataset, label_mode, fold, absent) if absent
                        else (family, dataset, label_mode, fold))

    print(f"Gate version: {args.gate_version}")
    print(f"Complete combinations: {len(combos)} / "
          f"{len(FAMILIES)*len(DATASETS)*len(LABEL_MODES)*len(FOLDS)}")
    for m in missing[:10]:
        print("  MISSING", m)
    print(f"Device: {device}\n", flush=True)

    sweep_rows, ablation_rows, summary_rows, control_rows = [], [], [], []

    for i, (family, dataset, label_mode, fold) in enumerate(combos, 1):
        tag = f"{family}/{dataset}/{label_mode}/fold{fold}"
        try:
            C = fp.load_components(family, dataset, label_mode, fold, device,
                                   gate_version=args.gate_version)
        except Exception as exc:
            print(f"[{i}/{len(combos)}] {tag}: FAILED — {exc}", flush=True)
            continue

        n_classes = len(C["class_ids"])
        key = dict(family=family, dataset=dataset, label_mode=label_mode, fold=fold)

        # Record the auditor's own substitution rate so the "random" arm can match it.
        base = fp.run_pipeline(C, 0.0, device, audit_mode="auditor")
        C["audit_conflict_rate"] = {
            "mri": float(np.mean([1 - r["mri_trusted"] for r in base])),
            "pet": float(np.mean([1 - r["pet_trusted"] for r in base])),
        }

        if not args.ablation_only:
            gate_cuts = fp.gate_thresholds_from_quantiles(C, device, GATE_QUANTILES)
            audit_cuts = fp.audit_thresholds_from_quantiles(C, device, AUDIT_QUANTILES)

            for gi, gq in enumerate(GATE_QUANTILES):
                gate_t = {"c2m": gate_cuts["c2m"][gi], "m2p": gate_cuts["m2p"][gi]}
                for aq, audit_t in zip(AUDIT_QUANTILES, audit_cuts["mri"]):
                    recs = fp.run_pipeline(C, gate_t, device,
                                           audit_mode="auditor", audit_threshold=audit_t)
                    s = fp.summarise(recs, n_classes)
                    sweep_rows.append({
                        **key, "gate_quantile": gq, "audit_quantile": aq,
                        "gate_threshold_c2m": gate_t["c2m"],
                        "gate_threshold_m2p": gate_t["m2p"],
                        "audit_threshold": audit_t,
                        **{k: s[k] for k in
                           ("accuracy", "weighted_f1", "macro_f1", "ece", "brier",
                            "mri_usage", "pet_usage", "mean_modalities",
                            "stop_clinical", "stop_clinical+MRI", "stop_clinical+MRI+PET",
                            "mri_audit_conflict_rate", "pet_audit_conflict_rate",
                            "majority_baseline")}})

            # Main operating point: median gate cut, auditor at its own boundary.
            mc = fp.gate_thresholds_from_quantiles(C, device, [0.5])
            mid = {"c2m": mc["c2m"][0], "m2p": mc["m2p"][0]}
            main = fp.run_pipeline(C, mid, device, audit_mode="auditor")
            summary_rows.append({**key, "gate_threshold_c2m": mid["c2m"],
                                 "gate_threshold_m2p": mid["m2p"],
                                 **fp.summarise(main, n_classes)})
            control_rows.append({**key, **fp.control_baselines(main, n_classes)})

        for mode in ABLATIONS:
            recs = fp.run_pipeline(C, 0.0, device, audit_mode=mode, seed=42)
            s = fp.summarise(recs, n_classes)
            ablation_rows.append({**key, "ablation": mode,
                                  **{k: s[k] for k in
                                     ("accuracy", "macro_f1", "ece", "mri_usage", "pet_usage",
                                      "mri_audit_conflict_rate", "pet_audit_conflict_rate")}})

        msg = f"[{i}/{len(combos)}] {tag}"
        if summary_rows and not args.ablation_only:
            s = summary_rows[-1]
            msg += (f": acc={s['accuracy']:.4f} (majority {s['majority_baseline']:.4f}) "
                    f"MRI {s['mri_usage']:.0%} PET {s['pet_usage']:.0%}")
        print(msg, flush=True)

    if sweep_rows:
        pd.DataFrame(sweep_rows).to_csv(RESULTS / "sweep_2d.csv", index=False)
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(RESULTS / "pipeline_summary.csv", index=False)
    if control_rows:
        pd.DataFrame(control_rows).to_csv(RESULTS / "control_baselines.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(RESULTS / "ablation.csv", index=False)

    print(f"\nWrote to {RESULTS}")
    for f in sorted(RESULTS.glob("*.csv")):
        print("  ", f.name)


if __name__ == "__main__":
    main()
