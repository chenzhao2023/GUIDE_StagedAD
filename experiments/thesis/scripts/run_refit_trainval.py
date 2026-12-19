"""Refit on train+val, using the epoch the first pass already selected on val.

Only one thing changes relative to the selection-study baseline: the model trains on
train+val instead of train alone. The epoch is not re-chosen — it is read back from that
run's own validation curve under the rule already in use (argmax val_accuracy), so any
difference in test accuracy is attributable to the extra subjects and nothing else.

Deliberately NOT using the rule that scored best in the selection study. Nine rules were
compared there on test; adopting the winner would be the same winner's-curse shortcut this
project has been correcting elsewhere. Holding the rule fixed keeps this a one-variable
experiment.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

STUDY = Path("/app/training_log/checkpoints_v7_selection_study")
OUT_ROOT = Path("/app/training_log/checkpoints_v7_refit_trainval")
TRAIN = "/app/training_framework/main_model/train_v7.py"
PYTHON = "/app/.venv/bin/python"

DATA_DIR = {"adni": "/app/adni_pet_clinical_aseg_package",
            "oasis": "/app/oasis_pet_clinical_aseg_package",
            "aibl": "/app/aibl_pet_clinical_aseg_package"}

DATASETS = ["adni", "oasis", "aibl"]
LABEL_MODES = ["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"]
FOLDS = [0, 1, 2, 3, 4]

# v7joint's deployed configuration, matching run_selection_study.sh exactly.
FIXED = ["--modalities", "clinical,mri,pet", "--batch_size", "32", "--lr", "0.00005",
         "--seed", "42", "--dim", "64", "--depth", "2", "--heads", "4",
         "--num_tokens", "1", "--dropout_rate", "0.2", "--attention_dropout", "0.2",
         "--lambda_epochs", "50", "--normalize", "--n_splits", "5",
         "--use_cvae", "--cvae_joint_training",
         "--cvae_weight", "0.1", "--cvae_beta", "1.0", "--cvae_gamma", "0.1",
         "--cvae_latent_dim", "64", "--cvae_hidden_dim", "256",
         "--cvae_joint_drop_pet_prob", "0.3", "--cvae_joint_drop_mri_prob", "0.3",
         "--discard_checkpoint"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    combos = [(d, lm, f) for d in DATASETS for lm in LABEL_MODES for f in FOLDS]
    print(f"Planned: {len(combos)} refits")

    for i, (dataset, label_mode, fold) in enumerate(combos, 1):
        tag = f"{dataset}_label{label_mode}_fold{fold}"
        hist = STUDY / f"sel_{tag}" / "training_history.csv"
        if not hist.exists():
            print(f"[{i}/{len(combos)}] {tag}: no selection-study run, skipped")
            continue

        h = pd.read_csv(hist)
        epoch = int(h.loc[h.val_accuracy.idxmax(), "epoch"])

        out = OUT_ROOT / f"refit_{tag}"
        if (out / "results.json").exists():
            print(f"[SKIP {i}/{len(combos)}] {tag}")
            continue

        cmd = [PYTHON, TRAIN, "--dataset", dataset, "--data_dir", DATA_DIR[dataset],
               "--label_mode", label_mode, "--fold", str(fold),
               "--epochs", str(epoch), "--refit_on_train_val",
               "--output_dir", str(out)] + FIXED
        print(f"[{i}/{len(combos)}] {tag}  epoch={epoch}", flush=True)
        if args.dry_run:
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (OUT_ROOT / f"refit_{tag}.log").open("w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print(f"  FAILED (see refit_{tag}.log)", flush=True)

    print("Finished")


if __name__ == "__main__":
    main()
