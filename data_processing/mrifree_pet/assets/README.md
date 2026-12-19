# Public resources used by the prototype

These are inputs from their original publishers. They are **not** presented as
the original Landau et al. (2023) tracer-specific template.

- `gaain/voi_ctx_2mm.nii` and `gaain/voi_WhlCbl_2mm.nii`: unmodified binary
  standard Centiloid cortical and whole-cerebellum masks, extracted from
  https://www.gaaindata.org/data/centiloid/Centiloid_Std_VOI.zip .
  Resource page: https://gaain.org/centiloid-project . Cite Klunk et al. (2015),
  DOI 10.1016/j.jalz.2014.11.009. Source URL and archive hash are in
  `gaain/source.json`. No subject data were downloaded.
- `rpop/Template_FBP_all.nii`: average Florbetapir PET template published by
  Leonardo Iaccarino and colleagues with rPOP. Source repository:
  https://github.com/LeoIacca/rPOP . The exact source commit is recorded in
  `rpop/source.json`. Cite Iaccarino et al. (2022), NeuroImage 246:118775,
  DOI 10.1016/j.neuroimage.2021.118775. Its licence and upstream README are
  preserved next to the template. The upstream licence is CC BY-NC-SA 4.0;
  observe its attribution, noncommercial and share-alike conditions.

The pipeline code in this project is newly written, not a copy of rPOP's MATLAB
implementation. It does not implement rPOP differential smoothing or use rPOP
conversion equations.

## Geometry handling

The downloaded GAAIN files have conflicting qform and sform headers: their
sform defines the expected MNI grid, while their qform reverses the Y/Z axes.
The shipped config explicitly selects **sform for those masks only**. Their
unmodified source files remain here. Used masks are resampled with nearest
neighbour interpolation in world coordinates to the PET-template grid and saved
with matching qform/sform. Source and used volumes are checked and recorded.
Both retain exactly their original volume on this template grid.

The template and GAAIN masks are both in MNI space but have different array
shapes/origins. Equal voxel size does not justify applying them by array index.
Subject PET qform/sform conflicts are rejected for inspection rather than
silently overridden. Inspect overlay QC before accepting any result.
