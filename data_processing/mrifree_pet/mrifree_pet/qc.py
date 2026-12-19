"""Static QC image intended for a human reviewer."""
from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np


def make_qc(pet, template, target, reference, affine, path: Path, title: str):
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / "mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Canonical RAS display makes the world orientation explicit.
    def ras(data):
        im = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
        return nib.as_closest_canonical(im)
    pi = ras(pet)
    p, t = pi.get_fdata(), ras(template).get_fdata()
    tm, rm = ras(target).get_fdata() > .5, ras(reference).get_fdata() > .5
    occupied = np.flatnonzero(np.any(tm | rm, axis=(0, 1)))
    indices = np.unique(np.round(np.linspace(occupied[0], occupied[-1], 8)).astype(int))
    fig, axes = plt.subplots(3, len(indices), figsize=(2.6 * len(indices), 8), squeeze=False)
    limits = [max(float(np.percentile(a[a > 0], 99)), 1e-6) for a in (p, t)]
    for column, z in enumerate(indices):
        z_mm = nib.affines.apply_affine(pi.affine, [0, 0, int(z)])[2]
        for row, data in enumerate((p, t, p)):
            ax = axes[row, column]
            ax.imshow(data[:, :, z].T, origin="lower", cmap="magma" if row == 0 else "gray",
                      vmin=0, vmax=limits[1 if row == 1 else 0])
            for mask, color in ((tm, "cyan"), (rm, "lime")):
                plane = mask[:, :, z].T
                if plane.any() and not plane.all():
                    ax.contour(plane, levels=[.5], colors=[color], linewidths=.6)
            if row == 2:
                plane = t[:, :, z].T
                if plane.max() > 0:
                    ax.contour(plane, levels=[limits[1] * .25, limits[1] * .6],
                               colors="yellow", linewidths=.4, alpha=.6)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"z={z_mm:.0f} mm")
    fig.suptitle(title + "\nPET / template / PET + template contours; cyan=CTX, green=whole cerebellum\n"
                 "RAS display: left of image = subject's left. Visual registration review REQUIRED.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_regional_qc(pet, labels, affine, path: Path, title: str):
    """Atlas boundary montage in all three anatomical planes; review remains manual."""
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / "mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import maximum_filter, minimum_filter

    p = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(pet, dtype=np.float32), affine)).get_fdata()
    lab = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(labels, dtype=np.int16), affine)).get_fdata()
    vmax = max(float(np.percentile(p[p > 0], 99)), 1e-6)
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    for axis in range(3):
        occupied = np.flatnonzero(np.any(lab > 0, axis=tuple(i for i in range(3) if i != axis)))
        indices = np.round(np.linspace(occupied[0], occupied[-1], 7)[1:-1]).astype(int)
        for column, index in enumerate(indices):
            image = np.take(p, index, axis=axis).T
            plane = np.take(lab, index, axis=axis).T
            edge = (maximum_filter(plane, size=3) != minimum_filter(plane, size=3)) & (plane > 0)
            ax = axes[axis, column]
            ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            ax.imshow(np.ma.masked_where(~edge, edge), origin="lower", cmap="autumn", vmin=0, vmax=1, alpha=.55)
            ax.set_title(f"{('Sagittal', 'Coronal', 'Axial')[axis]} slice {index}", fontsize=9)
            ax.set_axis_off()
    fig.suptitle(title + "\nTemplate atlas borders on registered PET; RAS display. Human regional QC required.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(path, dpi=110); plt.close(fig)
