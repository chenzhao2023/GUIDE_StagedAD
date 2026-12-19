"""Fold the re-run AIBL results (MRI = FreeSurfer aseg.stats, 335 dims) into the shared result CSVs.

Every AIBL row in these files came from models trained on the earlier pyradiomics MRI input and
is replaced here. tk1 (UDD without CAVE) was not re-run for AIBL, so its AIBL rows are dropped
rather than left stale. Copies of the original CSVs are in results/v2/_archive_aibl_radiomics_mri/.

Steps:
  1. full_modality.csv           v7joint AIBL rows recomputed here (same definition as
                                 dump_full_modality.py)
  2. gate_sweep_cave_fill_noauditor_all.csv, gate_cave_fill_records_all.csv
                                 <- *_aibl_aseg.csv written by run_gate_sweep_cave_fill.py
  3. missing_modality_cave_fill_v7joint_with_zero.csv  <- *_v7joint_aibl_aseg.csv
  4. missing_modality.csv        <- missing_modality_aibl_aseg.csv (missing_modality_eval.py)
"""
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "/app/training_framework/final_flow")
import full_pipeline as fp

R = Path("/app/training_framework/final_flow/results/v2")
LABEL_MODES = ["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"]


def replace_aibl(main_csv, new_csv, family_col="family"):
    main, new = pd.read_csv(R / main_csv), pd.read_csv(R / new_csv)
    keep = main[main["dataset"] != "aibl"]
    out = pd.concat([keep, new], ignore_index=True)
    out.to_csv(R / main_csv, index=False)
    print(f"{main_csv}: dropped {len(main) - len(keep)} AIBL rows, added {len(new)} -> {len(out)} rows")


def full_modality_aibl():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for lm in LABEL_MODES:
        for fold in range(5):
            C = fp.load_components("v7joint", "aibl", lm, fold, device, gate_version="v2")
            row = {"family": "v7joint", "dataset": "aibl", "label_mode": lm, "fold": fold}
            for split in ("val", "test"):
                s = fp.summarise(fp.run_pipeline(C, 0.0, device, split=split, audit_mode="none"),
                                 len(C["class_ids"]))
                for key in ("accuracy", "macro_f1", "weighted_f1", "auc", "ece", "brier"):
                    row[f"{split}_{key}"] = s[key]
                row[f"{split}_n"] = s["n_samples"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df["val_minus_test"] = df["val_accuracy"] - df["test_accuracy"]
    df.to_csv(R / "full_modality_aibl_aseg.csv", index=False)
    print(df.groupby("label_mode")[["val_accuracy", "test_accuracy"]].mean().round(4))


if __name__ == "__main__":
    full_modality_aibl()
    replace_aibl("full_modality.csv", "full_modality_aibl_aseg.csv")
    replace_aibl("gate_sweep_cave_fill_noauditor_all.csv", "gate_sweep_cave_fill_noauditor_aibl_aseg.csv")
    replace_aibl("gate_cave_fill_records_all.csv", "gate_cave_fill_records_aibl_aseg.csv")
    replace_aibl("missing_modality_cave_fill_v7joint_with_zero.csv",
                 "missing_modality_cave_fill_v7joint_aibl_aseg.csv")
    replace_aibl("missing_modality.csv", "missing_modality_aibl_aseg.csv")
