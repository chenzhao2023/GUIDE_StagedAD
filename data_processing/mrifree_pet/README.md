> Input update, 29 October 2026: `python run_mrifree.py` now discovers the ADNI CSV and raw image-ID DICOM folders inside `data/`. It checks metadata ownership, prepares a motion-corrected frame average, and keeps the compact output layout. Native resolution is explicitly unknown/unharmonized; DICOM timing is reported but unvalidated. See [current data-input guide](docs/DATA_INPUT_BN.md). Existing pilot descriptions below are historical.

> Current default output (29 October 2026): **`regional_measurements.csv`** contains global + regional SUVR and calculation/QC fields in one table. Run `.venv/bin/python run_mrifree.py`. See [simple output layout](docs/COMPACT_OUTPUT_BN.md). Older detailed-output descriptions below apply to `--full-output`.

# MRI-free AV45 PET — actual ADNI pilot

Run the prepared pipeline with `.venv/bin/python run_mrifree.py` or validate
inputs with `--check-only`. See [current run instructions in Bengali](RUN_PIPELINE_BN.md).
Each run uses a new timestamped output directory. This entry point generates
SUVR/QC outputs, not a presentation PDF.

Start with [START_HERE_BN.md](START_HERE_BN.md). The project now contains the
user's actual ADNI DICOM images and their preliminary SUVR results. Generated
synthetic demo inputs/results and the public demo CLI command were removed.
Synthetic fixtures remain confined to automated tests.

For a beginner's explanation of each folder and the complete DICOM-to-SUVR
workflow, read [the Bengali walkthrough](docs/ACTUAL_PIPELINE_WALKTHROUGH_BN.md).

**Presentation, 23 October 2026:**
[11-page PDF](reports/professor_2026-10-23/AV45_actual_data_preliminary_results.pdf),
[results](reports/professor_2026-10-23/RESULTS.md),
[Bengali speaking notes](reports/professor_2026-10-23/PRESENTATION_NOTES_BN.md).

## What was processed

- 2 participants, 4 unique acquisitions, 8 processing-version series.
- 768 actual DICOM files, 96 slices per series; all 8 series converted to NIfTI.
- Four explicitly labelled **6 mm** scans quantified with the user's approved
  rPOP FBP template + ANTs affine/SyN + GAAIN CL cortex/whole-cerebellum workflow.
- Legacy uniform-resolution series retained and converted separately. Their
  exact effective FWHM is unverified, so they are not relabelled 8 mm or pooled.

| Participant | Scan date | Image ID | Preliminary SUVR |
|---|---|---|---:|
| <subject_id> | 2011-06-10 | I<image_id> | 1.4262 |
| <subject_id> | 2011-06-20 | I<image_id> | 1.2987 |
| <subject_id> | 2013-05-13 | I<image_id> | 1.2567 |
| <subject_id> | 2015-05-26 | I<image_id> | 1.1891 |

These are **prototype-specific SUVRs**, not calibrated Centiloids or positivity
classifications. Human QC remains pending. A connected plot of repeat scans is
descriptive; no validated longitudinal slope or disease-progression inference
is reported.

## Reproducible inputs and outputs

```text
data/av45/<subject>/<image-id>/dicom/    original actual DICOM slices
data/av45/<subject>/<image-id>/nifti/    converted 3D PET + conversion records
data/metadata/                         user-provided XML metadata
data/metadata/source_exports/          preserved collection CSV
data/metadata/audit/                   per-image evidence, inventory and pairing
manifests/av45_pilot.csv                four real 6 mm scans
configs/av45_actual_6mm_preliminary.json current settings
outputs/av45_actual_6mm_preliminary/     quantitative outputs and transforms
reports/professor_2026-10-23/            presentation PDF, tables and QC figures
```

The original CSV collection filename contains `DEMO`; its rows identify actual
ADNI participant images. That original export is preserved and is not a
synthetic input. Existing source metadata and the external download ZIPs remain
unchanged. DICOMs were organized into per-image `dicom/` subdirectories.

## Commands

From the project root, using the prepared Python 3.12 environment:

```bash
# Inventory, organize and convert the supplied data (reuses recorded conversions).
.venv/bin/python scripts/prepare_actual_data.py

# Validate the actual manifest, resources and explicit timing policy.
.venv/bin/python -m mrifree_pet check \
  --config configs/av45_actual_6mm_preliminary.json \
  --manifest manifests/av45_pilot.csv

# Re-run to a NEW directory; existing nonempty runs are never overwritten.
.venv/bin/python -m mrifree_pet run \
  --config configs/av45_actual_6mm_preliminary.json \
  --manifest manifests/av45_pilot.csv \
  --output outputs/av45_actual_6mm_rerun_02

# Rebuild the current presentation from its recorded run.
.venv/bin/python scripts/build_professor_report.py

# Technical regression tests; synthetic fixtures do not enter actual manifests.
.venv/bin/python -m pytest -q
```

The CLI defaults to the actual-data config. The earlier config is retained only
as a historical snapshot in `docs/archive/av45_cl_prototype_v0_1.json`; it is not
a runnable current config because its relative paths are historical.

## Method and evidence limits

SUVR = mean uptake within the GAAIN CL cortical mask / mean uptake within the
GAAIN whole-cerebellum mask. Original PET uptake is linearly resampled after
registration; registration-copy clipping/scaling does not change the sampled
uptake. No extra smoothing, PVC or Centiloid conversion is applied.

The XML records show AC-PC registration and coregistration/averaging/smoothing
steps. Raw-parent protocol values (4 frames, 2 mm slice thickness) are kept
separate from processed image geometry (1.5 mm voxels). XML processing timestamps
are placeholders and are not treated as actual processing dates.

**Actual injection timing is unavailable.** Measured window columns are blank.
The nominal AV45 50–70 min protocol is recorded separately. This run explicitly
opts into preliminary processing with `allow_unverified_timing: true`; default
strict processing still refuses missing timing. Every output row warns
`post_injection_window_unverified`. Some processed DICOM times/durations are
placeholders and cannot establish the acquisition window.

This is **not an original Landau 2023 reproduction**. The user explicitly
approved preliminary results with the existing rPOP/ANTs variant. Original
Landau resource acquisition remains documented separately in
`docs/Landau_2023_original_resources_bn.md` and `assets/landau2023/`.

## Resources

- Template: `assets/rpop/Template_FBP_all.nii`, published by
  [Iaccarino et al./rPOP](https://github.com/LeoIacca/rPOP); exact commit and licence retained.
- Masks: `assets/gaain/voi_ctx_2mm.nii`, `voi_WhlCbl_2mm.nii`, from
  [GAAIN](https://gaain.org/centiloid-project); original source hash retained.
- Registration: ANTsPy 0.6.3. Converter: official local dcm2niix v1.0.20260724.
- Detailed source/geometry information: `assets/README.md`.
- Paper reference: Landau et al. 2023, DOI 10.1002/alz.12668; study notes retained.

## Regional SUVR extension

For atlas-based left/right, bilateral and reference-region SUVRs, see
[REGIONAL_SUVR_BN.md](docs/REGIONAL_SUVR_BN.md). Run `run_regional.py` to reuse an
existing registered batch, or use `configs/av45_regional_cvs35_preliminary.json`
with the normal batch command. This is a CVS35 DK/MNI152 research variant;
participant anatomical volumes and calibrated Centiloids are not inferred.


## Centiloid and amyloid-status tools (28 October 2026)

Run `.venv/bin/python run_biomarkers.py` to export a new biomarker table and a
copy of regional features with separate ADNI reference CL/status columns.
The four pilot scans have matching ADNI reference outcomes, but **our own
rPOP-template/ANTs pipeline has not been calibrated or clinically validated**.
Local CL/status remain withheld without method-matched replication evidence,
signed image QC, verified acquisition timing and an explicitly justified threshold.

See [research findings, validation scope and commands](docs/CENTILOID_AND_AMYLOID_STATUS_BN.md).
CLI commands: `centiloid-fit-candidate`, `centiloid-evaluate`,
`biomarkers-from-run`. Candidate fitting and numerical replication are distinct
from full new-method calibration or clinical certification. Original image and
measurement outputs are retained.

## Unified feature output

`pet_all_features.csv` is the primary one-row-per-PET table: global SUVR, every
regional SUVR and atlas volume, regional statistics/coverage/QC, global acquisition
and processing details, and optional separately identified biomarker/reference
outcomes. See [combined output instructions](docs/ALL_FEATURES_OUTPUT_BN.md).
`run_mrifree.py` now defaults to the regional-enabled config. Regional runs and
biomarker exports automatically write the combined file; `export-features` joins
existing results without image processing.
