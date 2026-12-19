# MRI-free PET pipeline v0.5: OASIS-3 and NACC

Last updated: 2026-11-23

v0.5 is a layer on top of the pipeline in this folder (code version 0.4.0, `mrifree_pet/`).
**No pipeline file was changed:** everything under `mrifree_pet/`, `configs/` and `assets/`
is exactly as received. v0.5 adds input adapters for two new datasets and an affine-only
registration variant, all in scripts outside this folder that call the pipeline's own
functions. Sections 1 to 4 are the overview and usage; sections 5 to 8 record the decisions,
runs and numbers behind them.

## 1. What v0.5 solves

| Problem in v0.4.0 | v0.5 |
|---|---|
| The pipeline reads only ADNI/LONI raw downloads. OASIS-3 PET are 4D BIDS NIfTI with `.json`/`.tsv` sidecars. | OASIS-3 adapter: reads the 4D NIfTI and sidecars, selects the uptake window, builds the pipeline's prepared inputs and manifests. |
| NACC PET are LONI raw DICOM, but only 235 of 569 pass the pipeline's audit: many series are longer than 20 min (25 or 30 min, or dynamic from injection), and Siemens mMR writes scatter correction as `3SCAT`, not `SCAT`. | NACC adapter: selects the ~20-min block closest to the nominal window using the DICOM injection time, accepts `3SCAT`. 529 of 569 PET become usable. |
| The affine + SyN PET-to-template registration compresses SUVR. Against the OASIS-3 PUP Centiloid: AV45 r = 0.43, slope 0.15; PiB r = 0.93, slope 0.51. The pipeline's own 243 ADNI raw FBP results show the same narrow band near 1.3. | Affine-only registration variant: AV45 r = 0.89, slope 0.90; PiB r = 0.98, slope 0.90. 62 of 63 PiB that failed with a folded SyN deformation now succeed. |
| No FBB support in the batch runner. | FBB added (template `configs/fbb_raw_native_regional.json`). |

## 2. Files

**Added (all outside this folder except the notebook and this README):**

| File | Role |
|---|---|
| `/app/data/oasis_data/scripts/build_mrifree_inputs_oasis.py` | OASIS-3 adapter: audit, window selection, motion correction and averaging, provenance, manifests (named `build_mrifree_inputs.py` until 2026-11-22) |
| `/app/data/nacc_data/scripts/build_mrifree_inputs_nacc.py` | NACC adapter: the same for LONI raw DICOM |
| `/app/data/oasis_data/scripts/run_mrifree_batch.py` | Shared by both datasets: runs `pipeline.run` per PET in parallel, merges results; `--registration affine` selects the variant |
| `mrifree_vs_pup_comparison.ipynb` | Comparison of SyN and affine-only with OASIS-3 PUP, plus NACC consistency checks (read only; it writes nothing) |
| `.venv_local/` | Working Python environment (section 7) |
| `README_v0.5.md` | This file |

The four Bengali documents of v0.4.0 were translated to English in place (section 7).

**Pipeline functions used, unchanged:**

| Function | Used for |
|---|---|
| `inputs.motion_average` | rigid alignment of the selected frames and duration-weighted average (both datasets) |
| `raw_audit.acquisition_check` | the 20-minute rule, applied to the selected frames (both datasets) |
| `pipeline.check`, `pipeline.read_manifest` | validation of every manifest and provenance file (both datasets) |
| `pipeline.run` | masks, global SUVR, regional SUVR, coverage check, QC images, provenance (both datasets) |
| `inputs.discover`, `raw_audit.audit_dicom`, `native_pet.stack_verified_dicom` | NACC: metadata, DICOM audit and frame grouping, conversion of each frame |

**What the affine-only variant replaces.** Only `registration.register`. When
`run_mrifree_batch.py` runs with `--registration affine`, it substitutes, at run time,
`register_affine`: the same function with the SyN stage and the Jacobian (folding) check
removed; the affine stage has identical settings. It also writes copies of the configs with
`registration.transform = "Affine"` and a `method_id` ending in `_affine_only` to
`<out>/configs/`, and each session's `provenance.json` records
`"variant": "affine_only_no_SyN"`. Output files and the 376 columns of
`regional_measurements.csv` are the same as v0.4.0, except that the warp fields and
`jacobian.nii.gz` do not exist.

## 3. How to use

Every dataset goes through two steps: its adapter, then the shared runner.

```text
dataset PET  ->  build_mrifree_inputs_<dataset>.py  ->  mrifree_pet/prepared/
             ->  run_mrifree_batch.py --registration affine  ->  mrifree_pet_affine/
```

Use the working environment:

```bash
PY=/app/data/MRI-Free_PET/.venv_local/bin/python
```

**OASIS-3** (run from `/app/data/oasis_data`; only PET in `oasis_dl/cohort/pairs.csv`):

```bash
$PY scripts/build_mrifree_inputs_oasis.py --out mrifree_pet/prepared --workers 5 && \
$PY scripts/run_mrifree_batch.py --prepared mrifree_pet/prepared --out mrifree_pet_affine --workers 8 --registration affine
```

**NACC** (run from `/app/data/nacc_data`; PET in the pair list
`nacc_dl/cohort/NACC_amyloid_PET_MRI_pairs_within_180_days_downsamling 1.csv`):

```bash
$PY scripts/build_mrifree_inputs_nacc.py --out mrifree_pet/prepared --workers 8 && \
$PY /app/data/oasis_data/scripts/run_mrifree_batch.py --prepared mrifree_pet/prepared --out mrifree_pet_affine --workers 8 --registration affine
```

Chain the two steps with `&&`, not `;`, so registration does not start after a failed
preparation.

**Useful options** (`--help` on each script lists all of them):

| Option | Script | Effect |
|---|---|---|
| `--check-only` | adapters | audit and window selection only; writes the audit table, no images |
| `--sessions ID ...` | adapters | only these PET (OASIS label such as `OAS3XXXX_AV45_d2430`, NACC image id such as `I<image_id>`) |
| `--tracer` | all | only one tracer |
| `--workers N` | all | parallel processes. Preparation needs up to about 4 GB per process for Siemens Vision images, so keep N x 4 GB below free memory |
| `--keep-frames` | OASIS adapter | keep the split and aligned single frames (deleted after averaging by default) |
| `--mrifree DIR` | all | location of this pipeline folder, if it is not `/app/data/MRI-Free_PET` |
| `--pet-dir`, `--pairs` | adapters | PET folder and pair list, if not at the default place inside the dataset folder |
| `--registration syn` | runner | the pipeline's original affine + SyN registration (default; not recommended, see section 1) |

**Reruns and interruptions.** Both steps can simply be run again: finished PET are reused
after their image hashes are checked, failed ones are retried. If a run is killed, delete
the case folders without `input_provenance.json` in `prepared/` first; the adapter refuses
to reuse them. If a worker process is killed (usually for lack of memory), the adapter
cleans up its sessions and exits with an error.

**Outputs.**

| File | Content |
|---|---|
| `mrifree_pet/prepared/audit.csv` | one row per PET: prepared or skipped, the reason, scanner, actual uptake window |
| `mrifree_pet/prepared/manifest_<TRACER>.csv` | the pipeline manifest for each tracer |
| `mrifree_pet_affine/<TRACER>/regional_measurements.csv` | one row per successful PET, 376 columns (`global_suvr`, 164 regional `*_SUVR`, status, warnings, `method_id`) |
| `mrifree_pet_affine/<TRACER>/failed_sessions.csv` | PET rejected by the pipeline's checks, with the error |
| `mrifree_pet_affine/<TRACER>/sessions/<id>/` | per-PET registered image, SUVR image, QC image, provenance |

## 4. Current results and limits

| Dataset | Tracer | Successful | Agreement with PUP (r / slope / positivity) |
|---|---|---:|---|
| OASIS-3 | AV45 | 693 of 695 prepared | 0.89 / 0.90 / 84% |
| OASIS-3 | PiB | 1,019 of 1,035 | 0.98 / 0.90 / 97% |
| NACC | FBB | 196 of 196 | no reference available |
| NACC | FBP | 27 of 27 | no reference available |
| NACC | PiB | 299 of 306 | no reference available |

* Values are research SUVR (GAAIN CTX / whole cerebellum), not Centiloid. The pipeline has
  no calibration; the slope is about 0.9 with a small negative offset, so a calibration
  (for example against PUP) is needed before values are read as Centiloid.
* SUVR of different tracers must not be pooled; in NACC, tracer and diagnosis are confounded.
* Affine-only is a variant, not a reproduction of Landau et al. (2023): template,
  registration and input preprocessing differ. A check against atrophy and visual QC of the
  registration are still outstanding.
* The v0.4.0 (SyN) OASIS-3 results remain in `/app/data/oasis_data/mrifree_pet/results/` for
  comparison only; their AV45 values are not usable.

## 5. OASIS-3 details

### 5.1 What the adapter does for each PET

1. **Checks the session**: the download is complete, file names match the folder, the
   tracer is consistent, decay correction is documented, frame times agree between `.tsv`
   and `.json`, and the injection/scan start times agree with the first frame.
2. **Selects the frames** inside the tracer's window and checks them with the pipeline's
   `acquisition_check`. The selected frames are read from the 4D file in one contiguous read
   (bit-identical to reading them one at a time).
3. **Aligns and averages the frames** with the pipeline's `motion_average`.
4. **Writes** `input_provenance.json` and one `manifest_<TRACER>.csv` per tracer, then
   validates the manifest with the pipeline's `check`. All paths are absolute.
5. **Skips ineligible PET** and writes the reason to `audit.csv`.

### 5.2 Decisions

**Tracers.** OASIS-3 amyloid PET uses AV45 (FBP) and PiB, not FBB (`lists/pet_sessions.csv`:
1,248 PiB, 779 AV45, 127 FDG; FDG was never downloaded). The tracer is read per session
(folder label and sidecar agree for all 2,025 sessions):

| Tracer | Template | Config |
|---|---|---|
| AV45 (FBP) | rPOP FBP | `configs/av45_raw_native_regional.json` |
| PiB | Turku/MAGIA PiB | `configs/pib_raw_native_regional.json` |

**Uptake windows.** AV45 uses 50 to 70 min, the pipeline's nominal window. PiB uses 40 to
60 min, a standard PiB SUVR window, because OASIS-3 PiB acquisitions end at 60 min. The
pipeline accepts any contiguous window of about 20 min for native-resolution input, so this
needed no code change; it marks these PiB rows with the warning
`dicom_reported_window_outside_nominal_50_70`.

**Timing.** Sidecar frame times are relative to injection.

| Case | Treatment | `timing_verification` |
|---|---|---|
| Clock times agree with the first frame (within 60 s) | Accepted | `dicom_reported_unvalidated` |
| A clock time is blank, and the scan is dynamic from 0 s | Taken to start at injection, as in the OASIS-3 protocol | `protocol_assumed` |
| Clock times are present but disagree | Skipped, because it is unknown which clock is wrong | n/a |

**Frame window tolerance.** A selected frame may start or end at most 10 s outside the
window; acquisitions shifted by more are skipped.

### 5.3 Eligibility (`pairs.csv`, 1,995 PET)

| Tracer | PET in pairs.csv | Eligible | Skipped |
|---|---:|---:|---:|
| AV45 | 770 | 695 | 75 |
| PiB | 1,225 | 1,035 | 190 |
| **Total** | **1,995** | **1,730** | **265** |

| Skipped | Reason |
|---:|---|
| 172 | Frames inside the window incomplete or shifted by more than 10 s |
| 80 | Injection/scan start clock times disagree with the frame times (minutes to 12 h) |
| 9 | Early-phase acquisition only; window not covered |
| 4 | Scan start missing on a non-dynamic scan, or `.tsv`/`.json` frame times differ |

The first two groups (252 PET) could be recovered by relaxing the rules; they are kept out.

### 5.4 Representative test

The 1,730 eligible PET fall into 23 categories (tracer x scanner x frame layout x timing
source). One PET per category, plus 3 extra PiB, ran end to end with SyN: all 6 AV45
categories and 15 of 17 PiB succeeded, with no category failing as a whole. The two failures
(`OAS3XXXX_PIB_d0423`, ECAT HR+; `OAS3XXXX_PIB_d0031`, Biograph 40) were rejected by the
pipeline's Jacobian check: tiny folds of 15 and 294 voxels (below 0.01% of the image, none
inside the target or reference masks); other seeds recovered only 1 of 4 attempts. The strict
check was kept: folding PET are reported as failed, not repaired.

### 5.5 Runs

**SyN run (v0.4.0 registration), 2026-11-18 to 2026-11-20**, output
`/app/data/oasis_data/mrifree_pet/results/`, logs `log/mrifree_prepare.log` and
`log/mrifree_run.log`. The first attempt produced no results (logs in
`log/failed_run_2026-11-18/`):

| Problem | Cause | Fix |
|---|---|---|
| All 619 FBP sessions failed with "Missing prepared raw input record" | Manifest paths were relative to the working directory, while the pipeline resolves them against the manifest's folder | Both scripts convert every path to an absolute path |
| Preparation stopped at 1,565 of 1,730 (`BrokenProcessPool`) | A worker was killed, most likely for lack of memory with 12 workers | Fewer workers; a killed worker's sessions are cleaned up and the script exits with an error |
| Registration started although preparation had failed | Commands chained with `;` | Chained with `&&` |

After the fix, the production commands were tested end to end on 7 PET covering the main
layouts; every SUVR was identical to the representative test. The 1,565 already prepared PET
passed the SHA-256 check and were reused.

**Cost per PET:**

| Step | Time | Peak RAM |
|---|---|---|
| Preparation | about 3.5 min | 1.4 GB |
| Preparation, Biograph Vision PiB | much longer | 3.5 to 3.8 GB |
| Registration and SUVR (AV45) | about 45 s | 0.9 GB |
| Registration and SUVR (Vision PiB, SyN) | about 4 min under load | 2.5 GB |

With 8 preparation workers the Vision PiB sessions made the machine swap, so preparation runs
with 5 workers and registration with 8.

**SyN result:**

| Tracer | Prepared | Successful | Failed: folding | Failed: reference coverage < 99.5% |
|---|---:|---:|---:|---:|
| AV45 | 695 | 692 | 0 | 3 |
| PiB | 1,035 | 954 | 63 | 18 |

PiB failures concentrate on ECAT HR+ (44 folding and 13 coverage failures out of 285). Disk
use is 197 GB (31 GB prepared inputs, 20 GB AV45, 147 GB PiB; each PiB warp field is about
48 MB). AV45 failed a sanity check: global SUVR does not separate clinical AD from CN
(median 1.35 vs 1.33) and correlates only weakly with PiB in 112 subjects with both tracers
within two years (r = 0.27), on every scanner and frame layout. The pipeline's own 243 ADNI
raw FBP results in `outputs/regional_measurements.csv` show the same compressed distribution
(median about 1.31), so the adapter is not the cause.

**Affine-only run, 2026-11-20**, output `/app/data/oasis_data/mrifree_pet_affine/` (42 GB),
log `log/mrifree_affine_run.log`, on the same 1,730 prepared PET.

### 5.6 Comparison with OASIS-3 PUP

Reference: `OASIS3_PUP.csv`, column `Centil_fSUVR_TOT_CORTMEAN` (FreeSurfer ROIs,
cerebellar cortex reference, no partial-volume correction). Our SUVR is converted with the
GAAIN Centiloid formulas (PiB `100 x (SUVR - 1.009) / 1.067`, FBP `175.4 x SUVR - 182.3`).
AUC is for PUP CL >= 20. The last two columns use a linear calibration to PUP fitted on the
same scans; 5-fold cross-validation by subject gives the same agreement.

| Tracer | Registration | Successful | Failed (folding / coverage) | With PUP | r | Slope | AUC | Residual SD (CL) | Positivity agreement |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| AV45 | SyN | 692 | 0 / 3 | 383 | 0.43 | 0.15 | 0.75 | 33.5 | 56% |
| AV45 | Affine only | 693 | 0 / 2 | 383 | 0.89 | 0.90 | 0.92 | 16.7 | 84% |
| PiB | SyN | 954 | 63 / 18 | 697 | 0.93 | 0.51 | 0.97 | 11.7 | 94% |
| PiB | Affine only | 1,019 | 0 / 16 | 752 | 0.98 | 0.90 | 0.99 | 6.5 | 97% |

**Why SyN was dropped.** Diagnostic tests on 120 PET per tracer with a PUP Centiloid (60
PUP-positive, 60 PUP-negative), same template, masks and SUVR code:

| Tracer | Variant | r with PUP CL | Slope | AUC | Median SUVR, PUP-neg / PUP-pos |
|---|---|---:|---:|---:|---|
| AV45 | Affine + SyN | 0.44 | 0.15 | 0.71 | 1.32 / 1.36 |
| AV45 | Affine + SyN, input smoothed to 8 mm | 0.48 | 0.13 | 0.72 | 1.27 / 1.30 |
| AV45 | Affine only | 0.91 | 0.90 | 0.94 | 1.02 / 1.33 |
| PiB | Affine + SyN | 0.93 | 0.52 | 0.97 | 1.00 / 1.32 |
| PiB | Affine only | 0.99 | 0.92 | 1.00 | 0.98 / 1.62 |

Smoothing does not help; dropping SyN restores agreement for both tracers. The deformable
PET-to-template step warps each scan towards the template's appearance and erases much of the
amyloid difference (AV45: SyN SUVR is about 1.16 + 0.15 x affine SUVR; PiB: 0.44 + 0.56 x).
62 of the 63 PiB that folded under SyN succeed with affine only. Figures: section 5 of
`mrifree_vs_pup_comparison.ipynb`.

## 6. NACC details

**Input.** `/app/data/nacc_data/nacc_dl/NACC_PET/`: 569 PET (LONI raw downloads, one folder of
single-frame DICOM slices per image id) from the pair list
`nacc_dl/cohort/NACC_amyloid_PET_MRI_pairs_within_180_days_downsamling 1.csv` (719 PET-MRI
pairs, de-duplicated by `pet_image_id`). Tracers: PiB 328, FBB 213, FBP 28.

**Rules relaxed by the adapter** (only while it runs; recorded in each PET's provenance):

| Rule in the pipeline | NACC data | What the adapter does |
|---|---|---|
| The whole series must be about 20 minutes | Many series are 25 or 30 minutes, or dynamic from injection | Picks the contiguous ~20-minute block whose start, relative to the DICOM injection time, is closest to the nominal start (FBB 90 min; PiB and FBP 50 min), at most 11 minutes away (10 plus 1 for clock rounding), and applies the pipeline's 20-minute check to that block. Without an injection time, the whole series is used only if it is itself about 20 minutes (`protocol_assumed`) |
| CorrectedImage must contain `SCAT` | Siemens mMR writes 3D scatter correction as `3SCAT` | Accepts `3SCAT` (78 PET) |

The bundled `dcm2niix` is not executable, so every frame is converted with the pipeline's
`stack_verified_dicom`; on NACC test frames it agreed with `dcm2niix` to within float rounding.
Only the affine-only variant was run on NACC.

**Eligibility.** With the pipeline's unmodified audit only 235 of 569 PET were usable. With the
adapter, 529 are prepared and 40 skipped:

| Skipped | Reason |
|---:|---|
| 9 | FBB: injection time about 12 h off (clock AM/PM error) |
| 7 | PiB: injection time after the scan start |
| 12 | PiB labelled 50 to 70 min, but the series starts 66 to 131 min after injection |
| 8 | Series starts too early; no 20-minute block near the nominal start |
| 4 | Missing slices |

Actual windows: PiB mostly 40 to 60 min (129) or 50 to 70 min (98); FBB mostly 90 to 110 min;
FBP about 50 to 70 min. Each PET's window is in `audit.csv`.

**Representative test.** One PET from each of 31 categories (tracer x series type x scanner x
frame count x scatter code) ran end to end: 31 of 31 succeeded.

**Result (2026-11-21).**

| Tracer | Prepared | Successful | Failed (reference coverage < 99.5%) | Median SUVR HC / MCI / AD |
|---|---:|---:|---:|---|
| FBB | 196 | 196 | 0 | 1.04 / 1.15 / 1.45 |
| FBP | 27 | 27 | 0 | 1.02 / 1.54 / 1.57 |
| PiB | 306 | 299 | 7 | 1.03 / 1.60 / 1.88 |

Outputs: `/app/data/nacc_data/mrifree_pet/prepared/` (19 GB) and
`/app/data/nacc_data/mrifree_pet_affine/{FBB,FBP,PIB}/` (13 GB); logs in
`/app/data/nacc_data/log/`.

**Limits.** No PUP-like reference exists: the ADSP-PHC amyloid table matches none of the 569
PET by subject and date. Tracer and diagnosis are confounded (FBB is mostly HC, AD is mostly
PiB). The NACC checks (SUVR by diagnosis, comparison with OASIS-3 for the same tracer, PiB
uptake window) are section 6 of `mrifree_vs_pup_comparison.ipynb`.

## 7. Environment and translations

**`.venv_local/`.** The original `.venv/` points to a conda installation that does not exist
on this machine; it was left untouched. `.venv_local/` uses Python 3.11 with the versions in
`requirements-tested.txt` (antspyx 0.6.3, numpy 2.3.5, scipy 1.15.3, nibabel, matplotlib,
pydicom), plus pandas, scikit-learn, `ipykernel`, `nbclient` and `nbformat` for the notebook
(Jupyter kernel *MRI-Free PET (.venv_local)*). Unit tests excluding the slow registration
tests: 171 passed, 1 failed, because `tools/dcm2niix/dcm2niix` lacks execute permission.
`dcm2niix` is not needed by either adapter.

**Translations.** Translated from Bengali to English in place, content otherwise unchanged;
file names still end in `_BN`, and some links point to files not in this copy (`manifests/`,
`scripts/`, `reports/`, several `docs/*_BN.md`).

| File | What changed |
|---|---|
| `START_HERE_BN.md` | Whole document translated |
| `RUN_PIPELINE_BN.md` | Whole document translated |
| `analysis.ipynb` | 10 markdown cells translated; code and saved outputs unchanged |
| `regional_suvr_pearson_correlation.ipynb` | 11 markdown cells translated; code and saved outputs unchanged |

## 8. Open issues

1. **Calibration.** No Centiloid conversion for the affine-only variant yet (section 4).
2. **Validation.** No visual QC of the registrations and no check against atrophy.
3. **Image noise and scanner harmonization.** ECAT HR+ and Biograph 40 PiB images are
   filtered-back-projection reconstructions with heavy streak noise and negative values. No
   scanner's images are smoothed to a common resolution.
4. **Skipped PET.** OASIS-3: 252 of 265 could be recovered by relaxing the frame-window
   tolerance or trusting frame times when clock times conflict. NACC: the 9 FBB with a 12 h
   clock error could be recovered with an AM/PM correction. All are kept out for now.
5. **Image QC findings, left as they are (decision 2026-11-20).** `OAS3XXXX_AV45_d0000` and
   `OAS3XXXX_AV45_d0006` contain identical image data; the last selected frame of
   `OAS3XXXX_AV45_d3396` is at 6% of the others; the last three frames of
   `OAS3XXXX_PIB_d0695` drop to 58%, 54% and 19%, more in the cerebellum; 23 AV45 sessions
   moved more than 8 mm between frames. All are processed normally.
6. **SyN results.** The 197 GB SyN output in `/app/data/oasis_data/mrifree_pet/results/` is
   kept for comparison only and can be deleted once no longer needed.
