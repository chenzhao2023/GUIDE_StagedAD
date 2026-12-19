"""Synthetic data only: exercises code, not biological/ADNI validity."""
from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from mrifree_pet.images import PipelineError, volume
from mrifree_pet.pipeline import REQUIRED, write_json


def create_demo(root: Path) -> tuple[Path, Path]:
    root = root.resolve()
    if root.exists() and any(root.iterdir()):
        raise PipelineError(f"Demo destination must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    xyz = np.indices((48, 48, 48), dtype=float)
    center = np.array([23, 25, 24])[:, None, None, None]
    radius = np.sqrt((((xyz - center) / np.array([1, 1.1, 1])[:, None, None, None]) ** 2).sum(0))
    target = (radius > 9) & (radius < 13) & (xyz[2] > 23)
    ref_distance = np.sqrt(((xyz - np.array([22, 23, 12])[:, None, None, None]) ** 2).sum(0))
    reference = ref_distance < 4
    data = np.where(radius < 18, 1.3, 0.).astype(np.float32)
    data[(radius > 7) & (radius < 15) & (xyz[2] > 21)] = 1.8
    data[ref_distance < 6] = 1.
    data = gaussian_filter(data, sigma=.5)
    affine = np.diag([2., 2., 2., 1.])
    affine[:3, 3] = [-46, -50, -48]
    nib.save(volume(data, affine), root / "template.nii.gz")
    moved_affine = affine.copy()
    moved_affine[:3, 3] += [4, -2, 2]
    nib.save(volume(data, moved_affine), root / "pet.nii.gz")
    nib.save(volume(target, affine), root / "target.nii.gz")
    nib.save(volume(reference, affine), root / "reference.nii.gz")
    cfg = {"method_id": "synthetic_demo_NOT_ADNI", "template": "template.nii.gz",
           "template_source": "synthetic phantom", "target_mask": "target.nii.gz",
           "reference_mask": "reference.nii.gz", "mask_source": "synthetic phantom",
           "mask_affine_policy": "strict", "tracer": "FBP",
           "registration": {"backend": "antspy", "transform": "SyN", "seed": 2026,
                            "aff_iterations": [100, 60, 40, 10], "reg_iterations": [20, 10, 0]},
           "min_coverage": .995, "max_mask_volume_change": .01, "calibration": None}
    write_json(root / "config.json", cfg)
    write_json(root / "ground_truth.json", {"unwarped_suvr": float(data[target].mean() / data[reference].mean()),
               "known_translation_mm": [4, -2, 2], "kind": "synthetic, not validation of patient data"})
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REQUIRED)
        w.writerow(["SYNTHETIC", "baseline", "DEMO", "pet.nii.gz", "AV45", "uniform_resolution", 6, 50, 70])
    return root / "config.json", root / "manifest.csv"

