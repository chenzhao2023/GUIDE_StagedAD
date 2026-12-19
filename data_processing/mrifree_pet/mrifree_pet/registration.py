"""ANTs implementation variant; deliberately not labelled a Landau replication."""
from __future__ import annotations

import os
import random
from pathlib import Path

import nibabel as nib
import numpy as np

from .images import PipelineError, volume


def register(pet: nib.Nifti1Image, fixed: nib.Nifti1Image, out: Path, settings: dict, native_support=None):
    # Set before importing ANTs/ITK. Record single-threaded, seeded execution.
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", str(out / "mplconfig"))
    import ants
    from ants.config import set_ants_deterministic

    if settings.get("transform") != "SyN":
        raise PipelineError("This prototype requires affine + deformable SyN registration")
    seed = settings.get("seed", 2026)
    # ANTsPy's deterministic=True mode requires a separate *Repro transform
    # family. Retain our explicitly configured SyN schedule and set its seed
    # through the package's configuration API instead.
    set_ants_deterministic(False, seed_value=seed)
    np.random.seed(seed)
    random.seed(seed)
    moving_path, fixed_path = out / "pet_input.nii.gz", out / "template_input.nii.gz"
    nib.save(pet, moving_path)
    nib.save(fixed, fixed_path)
    moving, target = ants.image_read(str(moving_path)), ants.image_read(str(fixed_path))
    # Only registration copies are robustly scaled/clipped. Quantitative uptake
    # is resampled from the original, unscaled PET after fitting transforms.
    def registration_copy(im):
        arr = im.numpy()
        positive = arr[arr > 0]
        if positive.size < 100:
            raise PipelineError("Too little positive PET/template signal for registration")
        scale = float(np.percentile(positive, 99.5))
        return im.new_image_like(np.clip(arr / scale, 0, 1).astype(np.float32))

    result = ants.registration(
        fixed=registration_copy(target), moving=registration_copy(moving),
        type_of_transform="SyN", outprefix=str(out / "ants_"),
        aff_metric="mattes", syn_metric="mattes",
        aff_iterations=tuple(settings.get("aff_iterations", [1000, 500, 250, 100])),
        reg_iterations=tuple(settings.get("reg_iterations", [60, 40, 20])),
        aff_shrink_factors=(6, 4, 2, 1), aff_smoothing_sigmas=(3, 2, 1, 0),
        singleprecision=True, verbose=False,
    )
    transforms = result["fwdtransforms"]
    warped = ants.apply_transforms(fixed=target, moving=moving, transformlist=transforms,
                                   interpolator="linear", defaultvalue=0)
    support = ants.apply_transforms(
        fixed=target, moving=moving.new_image_like(np.ones(moving.shape, dtype=np.float32) if native_support is None else native_support.get_fdata().astype(np.float32)),
        transformlist=transforms, interpolator="linear", defaultvalue=0,
    )
    # Read via disk to preserve NIfTI RAS versus ITK LPS convention correctly.
    warped_path, coverage_path = out / "pet_mni.nii.gz", out / "coverage_mni.nii.gz"
    ants.image_write(warped, str(warped_path))
    ants.image_write(support, str(coverage_path))
    w, cov = nib.load(warped_path), nib.load(coverage_path)
    if w.shape != fixed.shape or not np.allclose(w.affine, fixed.affine, atol=1e-4):
        raise PipelineError("Registration output grid disagrees with template")
    jacobian_path = out / "jacobian.nii.gz"
    deformation = next((p for p in transforms if str(p).endswith((".nii", ".nii.gz"))), None)
    jacobian = None
    if deformation:
        j = ants.create_jacobian_determinant_image(target, deformation, do_log=False)
        ants.image_write(j, str(jacobian_path))
        jdata = j.numpy()
        if not np.isfinite(jdata).all() or np.any(jdata <= 0):
            raise PipelineError("Nonpositive/non-finite deformation Jacobian; inspect registration")
        jacobian = {"minimum": float(jdata.min()), "maximum": float(jdata.max())}
    # Save normalized copies with unambiguous header forms.
    nib.save(volume(w.get_fdata(), fixed.affine), warped_path)
    nib.save(volume(cov.get_fdata(), fixed.affine), coverage_path)
    return w.get_fdata(), cov.get_fdata(), {
        "backend": "antspy", "settings": settings,
        "native_support": "motion-correction intersection" if native_support is not None else "full native FOV",
        "fwdtransforms": [str(Path(p).resolve()) for p in transforms],
        "invtransforms": [str(Path(p).resolve()) for p in result["invtransforms"]],
        "jacobian": jacobian, "threads": 1,
        "registration_intensity_copy": "clip at zero and positive-voxel 99.5th percentile; divide by that percentile",
        "affine_metric": "mattes", "deformable_metric": "mattes", "seed": seed,
        "quantification_interpolation": "linear; original unscaled uptake; no Jacobian modulation",
    }

