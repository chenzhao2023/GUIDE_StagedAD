# ADNIGO FBP processing

Run from the project directory:

```bash
bash run_adnigo_fbp.sh
```

This uses the external ADNIGO PET folder and original paired-T1 CSV, declares
FBP, and writes directly to `outputs/`. FBP uses
`configs/av45_raw_native_regional.json`. The default protocol checks remain
enabled; no experimental template, frame-policy bypass, or unverified native
input fallback is enabled. MRI images are not needed by this pipeline.

To audit without processing:

```bash
bash run_adnigo_fbp.sh --check-only --audit-report outputs/input_audit.csv
```

The CSV contains 247 unique PET IDs. I<image_id> has a conflicting FDG/AV45
description. Streaming records explicit-declaration tracer conflicts as per-scan
audit failures and continues checking other scans under the default settings.
Standalone discovery remains strict. Other protocol and
format failures are reported individually as well.

Completed global and regional rows are published incrementally in
`regional_measurements.csv`; failures are recorded in `failed_scans.csv` and
`pending_failed_scans.csv`. Repeating the command after the active run finishes
skips successful scans and retries remaining ones. Concurrent writers to the
same output are rejected. Original input files and CSV are unchanged.

Results are research SUVR values and need visual QC; this run does not provide
calibrated Centiloids or amyloid classification.

## Retry the remaining 68 scans

```bash
bash retry_adnigo_68.sh
```

The retry uses the fixed 68-ID snapshot `outputs/retry_68_scans.csv`. Completed
rows are skipped; new successful rows append directly to
`outputs/regional_measurements.csv`. The 179 previously completed results are
not recomputed. The live pending CSV shrinks after successful retries.

This explicitly selects `available-frames-no-timing`,
`--allow-unverified-native-inputs` and `--allow-unverified-metadata`. ECAT frames
are converted to NIfTI using NiBabel with calibration preserved; unknown ECAT
pose and HRRT orientation/calibration remain labelled unverified. All available
complete spatial volumes are used rather than enforcing four contiguous frames
or a 20-minute uptake window. Spatially incomplete groups may be excluded and
are recorded in provenance; missing slices are never synthesized.

The metadata override retains the user's FBP declaration for I<image_id> despite
the FDG/AV45 description conflict. For six DICOM scans with `DecayCorrection=NONE`
and `CorrectedImage=DECY`, existing intensity values are retained without an
extra decay correction. Those six scans also declare a series-wide slice count;
that interpretation is allowed only when all declared time slices and equally
sized regular spatial grids account for every file. `metadata_status` and
`metadata_warnings` record these conflicts in the result CSV and provenance.

The override requires an explicit tracer and a timing-unchecked frame policy.
It does not verify the tracer, resolve conflicting decay metadata, or validate
uptake ratios. Subject/date, finite voxel, spatial geometry, coverage and
registration checks remain active. A cached completion is reused only with the
same frame policy and both research opt-ins.

All 68 selected scans passed input audit on 2026-11-17; this does not guarantee
successful downstream conversion, registration or ROI coverage. The report is
`outputs/retry_68_input_audit.csv`. To repeat only the audit:

```bash
bash retry_adnigo_68.sh --check-only --audit-report outputs/retry_68_input_audit.csv
```
