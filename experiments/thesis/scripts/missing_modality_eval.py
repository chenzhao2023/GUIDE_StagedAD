"""How each model behaves when a modality is unavailable at test time.

The full-modality comparison is fought on the baselines' home ground: they receive a 1117-d
concatenation with every block present, which is what a flat early-fusion model is built for.
The premise of this thesis is the opposite situation — deciding what to acquire, and answering
before everything has been acquired. This measures that directly.

Four arms, because the comparison is only worth anything if the baselines get a fair chance:

  udd_native     the frozen UDD with the unavailable views masked. Dempster-Shafer treats a
                 masked view as vacuous evidence (alpha = 1), so nothing is imputed and nothing
                 is retrained.
  base_zero      the existing full-modality baseline, with the unavailable blocks zeroed at
                 test time. The naive deployment answer.
  base_mean      the same model, unavailable blocks filled with the TRAIN mean of each column.
                 Fairer than zeroing, and the standard fallback.
  base_retrained a baseline trained from scratch on only the available modalities. This is the
                 strong control: a site that never has PET would simply train without it.
                 Without this arm the experiment would be rigged, since the other two ask a
                 model to use a block it was told to expect.

base_retrained is produced separately by run_missing_modality_baselines.sh; this script reads
those runs if they exist and reports the arm as missing if they do not.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/app/training_framework/final_flow")
sys.path.insert(0, "/app/model/ClassicalML")
sys.path.insert(0, "/app/training_framework/main_model")
sys.path.insert(0, "/app/data_loader")

import full_pipeline as fp
from train_classical import concat_features
from train import compute_metrics, get_label_config
from dataloader import build_datasets_kfold
import joblib

RESULTS = Path("/app/training_framework/final_flow/results/v2")

# clinical is the anchor and is present in every scenario, so only PET and MRI are ever absent.
SCENARIOS = {
    "clinical": ("clinical",),
    "clinical+mri": ("clinical", "mri"),
    "clinical+pet": ("clinical", "pet"),
    "clinical+mri+pet": ("clinical", "mri", "pet"),
}

BASELINE_DIRS = {"svm_baseline": ("SVM", "svm_%s_label%s_%s_kernelrbf_C1.0_gammascale_seed42_fold%d"),
                 "random_forest": ("Random Forest", "rf_%s_label%s_%s_nest300_depth10_minleaf1_seed42_fold%d"),
                 "logistic_regression": ("Logistic Reg.", "lr_%s_label%s_%s_C1.0_maxiter2000_seed42_fold%d"),
                 "knn": ("KNN", "knn_%s_label%s_%s_k5_weightsuniform_seed42_fold%d"),
                 "xgboost": ("XGBoost", "xgb_%s_label%s_%s_nest300_depth4_lr0.05_sub0.8_col0.8_seed42_fold%d")}

DATA_DIR = {"adni": "/app/adni_pet_clinical_aseg_package",
            "oasis": "/app/oasis_pet_clinical_aseg_package",
            "aibl": "/app/aibl_pet_clinical_aseg_package"}

MOD_TAG_FULL = "clinical_mri_pet"


def block_slices(ds):
    """Column ranges of [PET | clinical | clinical_missing_mask | MRI] in the flat vector."""
    n_pet = ds.pet_matrix.shape[1]
    n_clin = ds.clinical_matrix.shape[1]
    n_mask = ds.clinical_missing_mask.shape[1]
    n_mri = ds.mri_matrix.shape[1]
    return {"pet": slice(0, n_pet),
            "mri": slice(n_pet + n_clin + n_mask, n_pet + n_clin + n_mask + n_mri)}


def udd_native(components, device, mask, split="test"):
    """Frozen UDD with the unavailable views masked out."""
    udd = components["udd"]
    y_true, y_prob = [], []
    for batch in components["loaders"][split]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        probs, _, _ = fp._forward(udd,
                                  pet if mask[0] else torch.zeros_like(pet),
                                  clin, cmask,
                                  mri if mask[2] else torch.zeros_like(mri),
                                  mask)
        y_true.append(batch["label_code"].numpy())
        y_prob.append(probs.detach().cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", default=["tk1", "v7joint"])
    parser.add_argument("--datasets", nargs="+", default=["adni", "oasis", "aibl"])
    parser.add_argument("--label_modes", nargs="+",
                        default=["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=str(RESULTS / "missing_modality.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    n_missing_retrained = 0

    for dataset in args.datasets:
        for label_mode in args.label_modes:
            for fold in args.folds:
                label_config = get_label_config(label_mode)
                num_classes = len(label_config["class_names"])

                # One dataset build per cell, shared by every baseline arm.
                ds, subsets, split_info = build_datasets_kfold(
                    dataset=dataset, data_dir=DATA_DIR[dataset],
                    label_map=label_config["label_map"], n_splits=5, fold=fold,
                    seed=42, normalize=True)
                idx = split_info["indices"]
                train_idx = idx["train"] if isinstance(idx, dict) else idx[0]
                test_idx = idx["test"] if isinstance(idx, dict) else idx[2]
                X_train, _ = concat_features(ds, train_idx)
                X_test, y_test = concat_features(ds, test_idx)
                blocks = block_slices(ds)
                train_means = X_train.mean(axis=0)

                for scen, mods in SCENARIOS.items():
                    absent = [m for m in ("pet", "mri") if m not in mods]

                    # --- UDD, native masking ---
                    mask = ["pet" in mods, "clinical" in mods, "mri" in mods]
                    for family in args.families:
                        C = fp.load_components(family, dataset, label_mode, fold, device,
                                               gate_version="v2")
                        yt, yp = udd_native(C, device, mask)
                        m = compute_metrics(yt, yp.argmax(1), yp, num_classes)
                        rows.append({"arm": "udd_native", "model": f"UDD ({family})",
                                     "dataset": dataset, "label_mode": label_mode,
                                     "fold": fold, "scenario": scen, **m})

                    # --- baselines: impute at test time, model unchanged ---
                    for folder, (name, pattern) in BASELINE_DIRS.items():
                        p = Path("/app/training_log") / folder / (
                            pattern % (dataset, label_mode, MOD_TAG_FULL, fold))
                        # XGBoost serialises to best_model.json via its own Booster
                        # format; the sklearn baselines use joblib. Checking only for
                        # the .pkl silently dropped every XGBoost row, including its
                        # base_retrained arm, from an earlier version of this file.
                        pkl, xgb_json = p / "best_model.pkl", p / "best_model.json"
                        if pkl.exists():
                            model = joblib.load(pkl)
                        elif xgb_json.exists():
                            import xgboost as xgb
                            model = xgb.XGBClassifier()
                            model.load_model(str(xgb_json))
                        else:
                            continue
                        for arm, fill in [("base_zero", 0.0), ("base_mean", None)]:
                            Xa = X_test.copy()
                            for mod in absent:
                                sl = blocks[mod]
                                Xa[:, sl] = 0.0 if fill == 0.0 else train_means[sl]
                            yp = model.predict_proba(Xa)
                            m = compute_metrics(y_test, yp.argmax(1), yp, num_classes)
                            rows.append({"arm": arm, "model": name, "dataset": dataset,
                                         "label_mode": label_mode, "fold": fold,
                                         "scenario": scen, **m})

                        # --- baselines: retrained on the available modalities only ---
                        tag = "_".join(m_ for m_ in ("clinical", "mri", "pet") if m_ in mods)
                        rp = Path("/app/training_log") / folder / (
                            pattern % (dataset, label_mode, tag, fold))
                        if (rp / "results.json").exists():
                            r = json.loads((rp / "results.json").read_text())
                            rows.append({"arm": "base_retrained", "model": name,
                                         "dataset": dataset, "label_mode": label_mode,
                                         "fold": fold, "scenario": scen, **r["test"]})
                        else:
                            n_missing_retrained += 1

                print(f"{dataset}/{label_mode}/fold{fold} done "
                      f"({len(rows)} rows)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {len(df):,} rows to {args.out}")
    if n_missing_retrained:
        print(f"base_retrained runs not found: {n_missing_retrained} "
              f"(run run_missing_modality_baselines.sh to fill them in)")
    print(df.groupby(['arm', 'scenario'])['accuracy'].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
