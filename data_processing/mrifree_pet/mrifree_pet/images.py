"""Image geometry and quantitative sampling. World coordinates, never array shape alone."""
from __future__ import annotations

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


class PipelineError(ValueError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def volume(data: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    """Write matching qform/sform, with a millimetre spatial coordinate system."""
    out = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    out.set_qform(affine, code=2)
    out.set_sform(affine, code=2)
    out.header.set_xyzt_units("mm")
    return out


def load_volume(path: Path, affine_policy: str = "strict") -> tuple[nib.Nifti1Image, dict]:
    if not path.is_file():
        raise PipelineError(f"Missing image: {path}")
    im = nib.load(path)
    if len(im.shape) == 4 and im.shape[-1] == 1:
        data = im.get_fdata(dtype=np.float32)[..., 0]
    elif len(im.shape) == 3:
        data = im.get_fdata(dtype=np.float32)
    else:
        raise PipelineError(f"{path}: need one averaged 3D PET/mask, got shape {im.shape}; do not silently average dynamic frames")
    if not np.isfinite(data).all():
        raise PipelineError(f"{path}: non-finite voxel values")
    if im.header.get_xyzt_units()[0] != "mm":
        raise PipelineError(f"{path}: spatial units must be explicitly mm; inspect and correct the header first")
    q, qc = im.get_qform(coded=True)
    s, sc = im.get_sform(coded=True)
    conflict = bool(qc and sc and not np.allclose(q, s, atol=0.01, rtol=0))
    if affine_policy == "sform":
        if not sc:
            raise PipelineError(f"{path}: explicit sform policy requires a coded sform")
        affine = s
    elif affine_policy == "strict":
        if conflict:
            raise PipelineError(f"{path}: qform/sform conflict; inspect orientation before processing")
        if not (qc or sc):
            raise PipelineError(f"{path}: no coded spatial affine")
        affine = im.affine
    else:
        raise PipelineError(f"Unknown affine policy: {affine_policy}")
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise PipelineError(f"{path}: invalid spatial affine")
    meta = {
        "path": str(path), "sha256": sha256(path), "shape": list(data.shape),
        "affine": affine.tolist(), "affine_policy": affine_policy,
        "qform_sform_conflict": conflict,
        "spatial_units_in_file": im.header.get_xyzt_units()[0],
    }
    return volume(data, affine), meta


def binary_mask(path: Path, fixed: nib.Nifti1Image, policy: str, max_change: float):
    im, meta = load_volume(path, policy)
    data = im.get_fdata()
    if not np.logical_or(np.isclose(data, 0, atol=1e-6), np.isclose(data, 1, atol=1e-6)).all():
        raise PipelineError(f"{path}: expected binary 0/1 mask, not probability or atlas labels")
    src = data > 0.5
    if not src.any():
        raise PipelineError(f"{path}: empty mask")
    # Resample masks in physical space with nearest-neighbour interpolation.
    mapped = resample_from_to(volume(src, im.affine), (fixed.shape, fixed.affine), order=0)
    mask = mapped.get_fdata() > 0.5
    before = float(src.sum() * abs(np.linalg.det(im.affine[:3, :3])))
    after = float(mask.sum() * abs(np.linalg.det(fixed.affine[:3, :3])))
    change = abs(after - before) / before
    if change > max_change:
        raise PipelineError(f"{path}: mask volume changes by {change:.1%} on template grid; check coverage, resolution and MNI space")
    meta.update({"source_volume_mm3": before, "used_volume_mm3": after, "voxel_count": int(mask.sum())})
    return mask, meta


def measure(pet: np.ndarray, support: np.ndarray, target: np.ndarray,
            reference: np.ndarray, min_coverage: float) -> dict:
    if not (pet.shape == support.shape == target.shape == reference.shape):
        raise PipelineError("PET, coverage and masks must have the same grid")
    if not np.isfinite(pet).all() or not np.isfinite(support).all():
        raise PipelineError("Warped PET or support has non-finite values")
    if not target.any() or not reference.any() or np.any(target & reference):
        raise PipelineError("Target/reference masks must be nonempty and disjoint")
    out = {}
    for name, mask in (("target", target), ("reference", reference)):
        covered = support[mask] >= 0.999
        coverage = float(covered.mean())
        if coverage < min_coverage:
            raise PipelineError(f"{name} coverage {coverage:.1%} < {min_coverage:.1%}; incomplete field of view or failed registration")
        values = pet[mask]
        # Retain every ROI voxel, including zero/negative reconstruction values.
        # Do not improve an SUVR by silently discarding inconvenient voxels.
        out[f"{name}_mean"] = float(values.mean(dtype=np.float64))
        out[f"{name}_voxels"] = int(mask.sum())
        out[f"{name}_coverage"] = coverage
        out[f"{name}_nonpositive_fraction"] = float((values <= 0).mean())
    if out["reference_mean"] <= 0 or out["target_mean"] <= 0:
        raise PipelineError("Target and reference means must be positive")
    out["suvr"] = out["target_mean"] / out["reference_mean"]
    out["warnings"] = [f"{n}_nonpositive_voxels" for n in ("target", "reference")
                       if out[f"{n}_nonpositive_fraction"] > 0.01]
    return out

