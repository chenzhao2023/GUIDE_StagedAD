# Generate MRI-free PET outputs yourself

Open the project in VS Code and choose **Terminal → New Terminal**. The
terminal's current folder must be `MRI-Free_PET`. Use the prepared `.venv` environment.

## 1. Input check only

```bash
.venv/bin/python run_mrifree.py --check-only
```

At the end it shows `Input check passed: 4 scans`. This does not run registration.

## 2. Full processing

```bash
.venv/bin/python run_mrifree.py
```

This reads the four actual AV45 PET scans in `manifests/av45_pilot.csv` and uses
`configs/av45_actual_6mm_preliminary.json` to produce registration, SUVR and
QC outputs. The full output path is shown in the terminal at the start. Default output:

```text
outputs/av45_run_<date_time>/
├── measurements.csv
├── visual_review.csv
├── run_report.json
├── preflight.json
├── config_resolved.json
├── target_used.nii.gz
├── reference_used.nii.gz
└── <one folder per scan>/
    ├── pet_mni.nii.gz
    ├── suvr_mni.nii.gz
    ├── qc.png
    ├── provenance.json
    └── registration transforms and other QC images
```

The main pipeline creates `qc.png`. This runner does not create the earlier
report-stage `orthogonal_qc.png` or the presentation PDF.

Each run gets its own timestamped folder. Existing results are never overwritten.
To choose your own folder name:

```bash
.venv/bin/python run_mrifree.py --output outputs/av45_my_run_01
```

The folder must be new or empty. If you reuse a name next time, choose a new one.

## 3. What should you check when it finishes?

Expect per-scan progress in the terminal and, at the end, `processed: 4` and
`failed: 0`. If a scan fails, look at the `error` column of `measurements.csv`
and the `error.txt` of the corresponding case. Then:

1. Open the `suvr` column of `measurements.csv`.
2. Open each scan's `qc.png` and check the PET/template and mask placement.
3. Record the reviewer's decision in `visual_review.csv`. Completion of the
   automatic processing does not mean that human QC has passed.

This workflow gives a preliminary global cortical/whole-cerebellum SUVR. It does
not perform Centiloid calibration or amyloid positive/negative classification.
The actual post-injection timing remains unverified. This is not an original
Landau reproduction.

The input NIfTI files already exist, so DICOM conversion is not needed again. Keep
`data/`, `assets/`, `configs/`, `manifests/`, `mrifree_pet/` and `.venv/`.
You do not need to delete old outputs just to create a new result.

## 4. Equivalent command for running the main pipeline directly

```bash
.venv/bin/python -m mrifree_pet run \
  --config configs/av45_actual_6mm_preliminary.json \
  --manifest manifests/av45_pilot.csv \
  --output outputs/av45_my_run_02
```

`run_mrifree.py` calls the same processing function; it adds simple default
paths and a new output name. In the Python code, processing starts at `run()` in
`mrifree_pet/pipeline.py`.
