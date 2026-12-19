"""Missing-modality inference: CAVE-generated vs masked, over every dataset and task.

Generalises the ADNI-only scratch script that produced missing_modality_cave_fill.csv.
Same frozen checkpoints and test folds as missing_modality.csv (udd_native rows), so the two
files are directly comparable. Scenarios:
  clinical      -- MRI and PET missing, CAVE generates both from clinical alone
  clinical+mri  -- PET missing, generated from clinical+MRI
  clinical+pet  -- MRI missing, generated from clinical+PET
Output: results/v2/missing_modality_cave_fill_<tag>.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(P.TRAINING))
import full_pipeline as fp

SCENARIOS = {
    "clinical":     dict(mask=[False, True, False], gen_pet=True,  gen_mri=True),
    "clinical+mri": dict(mask=[False, True, True],  gen_pet=True,  gen_mri=False),
    "clinical+pet": dict(mask=[True, True, False],  gen_pet=False, gen_mri=True),
}
MASK_ALL = [True, True, True]
OUT_DIR = (P.THESIS_FLOW / "results" / "v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="v7joint")
    ap.add_argument("--datasets", nargs="+", default=["adni", "oasis", "aibl"])
    ap.add_argument("--label_modes", nargs="+",
                    default=["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="all")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for dataset in args.datasets:
        for label_mode in args.label_modes:
            for fold in args.folds:
                C = fp.load_components(args.family, dataset, label_mode, fold, device,
                                       gate_version="v2")
                udd, cvae, n_classes = C["udd"], C["cvae"], len(C["class_ids"])
                for scenario, cfg in SCENARIOS.items():
                    y, pm, pg, pz = [], [], [], []
                    with torch.no_grad():
                        for batch in C["loaders"]["test"]:
                            clin = batch["clinical_features"].to(device)
                            cmask = batch["clinical_missing_mask"].to(device)
                            pet = batch["pet_features"].to(device)
                            mri = batch["mri_aseg_features"].to(device)
                            pet_in = torch.zeros_like(pet) if cfg["gen_pet"] else pet
                            mri_in = torch.zeros_like(mri) if cfg["gen_mri"] else mri
                            p_masked, _, _ = fp._forward(udd, pet_in, clin, cmask, mri_in, cfg["mask"])
                            recon = cvae.reconstruct(
                                clin, cmask,
                                pet_features=None if cfg["gen_pet"] else pet,
                                mri_features=None if cfg["gen_mri"] else mri)
                            p_gen, _, _ = fp._forward(
                                udd, recon["pet"] if cfg["gen_pet"] else pet, clin, cmask,
                                recon["mri"] if cfg["gen_mri"] else mri, MASK_ALL)
                            # zero-fill: missing block set to 0 (= training mean after
                            # standardization) and fed as if measured, no masking
                            p_zero, _, _ = fp._forward(udd, pet_in, clin, cmask, mri_in, MASK_ALL)
                            pz.append(p_zero.cpu().numpy())
                            y.append(batch["label_code"].numpy())
                            pm.append(p_masked.cpu().numpy())
                            pg.append(p_gen.cpu().numpy())
                    y, pm, pg, pz = np.concatenate(y), np.concatenate(pm), np.concatenate(pg), np.concatenate(pz)
                    row = {"family": args.family, "dataset": dataset, "label_mode": label_mode,
                           "fold": fold, "scenario": scenario}
                    for tag, p in [("masked", pm), ("generated", pg), ("zero", pz)]:
                        m = fp.compute_metrics(y.tolist(), p.argmax(1).tolist(), p, n_classes)
                        for k in ["accuracy", "macro_f1", "weighted_f1", "auc", "ece", "brier"]:
                            if k in m:
                                row[f"{k}_{tag}"] = m[k]
                    rows.append(row)
                    print(f"{dataset} {label_mode} fold{fold} {scenario:<13} "
                          f"masked={row['accuracy_masked']:.4f} "
                          f"generated={row['accuracy_generated']:.4f} zero={row['accuracy_zero']:.4f}", flush=True)

    out = args.out_dir / f"missing_modality_cave_fill_{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
