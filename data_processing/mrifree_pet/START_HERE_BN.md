# Your actual ADNI AV45 project: start here

**To generate outputs yourself:** `.venv/bin/python run_mrifree.py`.
To run a check first, add `--check-only` at the end.
Follow the [current run instructions](RUN_PIPELINE_BN.md). This creates SUVR and
QC outputs in a new timestamped folder; it does not create a PDF.

**The project is now organized around actual participant data.** The earlier
synthetic demo inputs, results and demo command have been removed. With your
permission, the preliminary results were produced with the existing rPOP PET
template and ANTs registration. This is not an original Landau reproduction,
and the report states this clearly.

**To understand each folder, the registration and the SUVR calculation using one actual scan:**
[complete Bengali walkthrough](docs/ACTUAL_PIPELINE_WALKTHROUGH_BN.md).

## Which files should you show the professor tomorrow?

Open the [PDF presentation](reports/professor_2026-10-23/AV45_actual_data_preliminary_results.pdf)
first. It contains the dataset, method, actual SUVRs, registration QC for each
scan, a descriptive repeat-scan plot, limitations and next steps.

Keep these alongside it:

- [Actual result table](reports/professor_2026-10-23/RESULTS.md).
- [Bengali speaking notes](reports/professor_2026-10-23/PRESENTATION_NOTES_BN.md).
- [Processing output CSV](outputs/av45_actual_6mm_preliminary/measurements.csv).
- [Raw-to-result scan inventory](data/metadata/audit/scan_inventory.csv).

## How many scans are actually in your data?

There are 4 separate acquisitions from 2 participants. Each acquisition has two
processing versions, so there are 8 series in total. Each series has 96 DICOM
slices, for 768 slices in total. The two versions of the same acquisition were
not counted as two independent scans.

| Participant | Scan date | Legacy uniform ID | Explicit 6 mm ID |
|---|---|---|---|
| <subject_id> | 2011-06-10 | I<image_id> | I<image_id> |
| <subject_id> | 2011-06-20 | I<image_id> | I<image_id> |
| <subject_id> | 2013-05-13 | I<image_id> | I<image_id> |
| <subject_id> | 2015-05-26 | I<image_id> | I<image_id> |

Pairing matched the subject, the date and the same original raw Image ID in the
XML. The exact FWHM of the older version is not confirmed, so it was not
labelled 8 mm by assumption.

## Which input produced which result?

Numerical results are reported only for the four actual images with an explicit 6 mm label:

| Image ID | Participant / date | Preliminary SUVR |
|---|---|---:|
| I<image_id> | <subject_id> / 2011-06-10 | 1.4262 |
| I<image_id> | <subject_id> / 2011-06-20 | 1.2987 |
| I<image_id> | <subject_id> / 2013-05-13 | 1.2567 |
| I<image_id> | <subject_id> / 2015-05-26 | 1.1891 |

All eight series have been converted to NIfTI. The legacy versions were not
mixed into the result batch.

## The method in simple terms

```text
Your averaged AV45 PET
→ 3D NIfTI from DICOM
→ ANTs affine + SyN registration to the rPOP FBP PET template
→ GAAIN cortical target and whole-cerebellum reference masks
→ target mean / reference mean = SUVR
→ QC images, CSV and provenance records
```

Template: `assets/rpop/Template_FBP_all.nii`.
Target: `assets/gaain/voi_ctx_2mm.nii`.
Reference: `assets/gaain/voi_WhlCbl_2mm.nii`.
Actual configuration: `configs/av45_actual_6mm_preliminary.json`.

The template is a standard PET image. A mask is the boundary that defines which
voxels are measured for a region. Registration brings your PET into the
template coordinate system. Your own MRI was not needed.

## Folder structure

```text
MRI-Free_PET/
├── START_HERE_BN.md
├── README.md
├── assets/                            template, masks and source/licence records
├── configs/
│   └── av45_actual_6mm_preliminary.json
├── data/
│   ├── av45/
│   │   └── SUBJECT_ID/IMAGE_ID/
│   │       ├── dicom/                 actual original slices
│   │       └── nifti/                 converted PET + conversion log/JSON
│   ├── metadata/
│   │   ├── ADNI2/                     original user-provided XML
│   │   ├── source_exports/            original collection CSV copy
│   │   └── audit/                     evidence, hashes, inventory and pairing
│   └── DEMO_MRIfree_PET_10_22_2026.csv  actual collection export; not synthetic
├── manifests/av45_pilot.csv            the four actual 6 mm scans
├── mrifree_pet/                        pipeline code
├── scripts/                           data preparation and presentation builder
├── outputs/av45_actual_6mm_preliminary/
├── reports/professor_2026-10-23/        presentation and result bundle
└── tests/                             software regression fixtures only
```

The DICOM files are organized by their actual IDs. The source XML, collection
export and original download ZIPs have not been damaged or modified. The word
`DEMO` in the collection's original name does not make the actual ADNI data
synthetic; the name is kept for provenance.

## What the outputs mean

- `measurements.csv`: SUVR, target/reference means and coverage for each scan.
- `pet_mni.nii.gz`: registered PET.
- `suvr_mni.nii.gz`: image normalized by the reference mean.
- `qc.png`: axial PET/template/mask overlay.
- `orthogonal_qc.png`: axial/coronal/sagittal views.
- `provenance.json`: actual input hashes, template/mask hashes, settings and software.
- `visual_review.csv`: worksheet where the human reviewer records decisions.

`needs_visual_review` is kept even when the automatic checks pass. Human QC is
still pending; 100% coverage alone is not full proof of anatomical registration.

## Which limitations should you state clearly to the professor?

1. This is a **preliminary prototype** on actual PET; it is not the original Landau method.
2. The injection time was not available. The actual acquisition-window columns
   are blank, and the nominal AV45 50–70-minute protocol is recorded in a
   separate field. Do not describe the timing as verified.
3. The processed spacing is 1.5 mm. The XML gives a raw-parent slice thickness
   of 2 mm and a frame count of 4; these are not the same as the processed resolution.
4. No Centiloid conversion or positive/negative classification was performed.
5. Three visits of one participant are shown descriptively; no validated
   longitudinal slope or disease progression is claimed.
6. Next steps: human QC, acquisition/QC tables, and broader validation against
   matching ADNI summaries.

## To run it again

From the project root:

```bash
.venv/bin/python -m mrifree_pet check \
  --config configs/av45_actual_6mm_preliminary.json \
  --manifest manifests/av45_pilot.csv

.venv/bin/python -m mrifree_pet run \
  --config configs/av45_actual_6mm_preliminary.json \
  --manifest manifests/av45_pilot.csv \
  --output outputs/av45_actual_6mm_rerun_02
```

Existing nonempty outputs are never overwritten; give each new run a new name.
Rebuild the presentation: `.venv/bin/python scripts/build_professor_report.py`.
The earlier download and original-method guides are kept in `docs/` for
reference. For the current actual-data workflow, follow this guide and the README.
