# Available-frame retry and current failure tracking

`--frame-policy available-frames-no-timing` uses all available complete spatial volumes: a single 3D volume is retained; multiple volumes are rigidly aligned to the first and averaged. Early/late labels, uptake-window eligibility, duration-total and inter-frame gap rules are not applied. No frames are fabricated, padded or arbitrarily selected to make four. Existing `protocol` and `four-frame-no-timing` modes remain available.

Ownership/date matching, supported file formats/orientation, documented PET corrections and units, spatial geometry, slice completeness and coverage checks remain active. Thus missing or ambiguously oriented data can still fail. Scans lacking required information need source-data recovery or a verified conversion, rather than a software bypass.

When positive recorded durations exist for all frames, they are used as averaging weights. Otherwise equal frame weights are used and recorded. Unequal-exposure DICOM CNTS frames are first converted from rescaled counts to counts/second by dividing by each recorded duration, then duration-weighted. This exposure normalization does not invent a counts-to-Bq calibration. New rows include `prepared_units` to distinguish CPS from original CNTS.

Output metadata:

- `frame_policy=available-frames-no-timing`
- `timing_verification=not_evaluated_available_frames`
- `suvr_interpretation=timing_unchecked_research_ratio`
- Actual and nominal uptake-window columns remain blank.

These are research uptake ratios, not validated late-phase amyloid measures or calibrated Centiloid values. Source metadata and duration/weighting provenance remain retained.

Failure tracking:

- `failed_scans.csv`: append-only attempt history, including IDs that later succeed.
- `pending_failed_scans.csv`: the latest failure per image ID, excluding IDs with successful global+regional rows in `regional_measurements.csv`. Refreshed at stream start and after each processed/failed scan.
- `progress.json`: current-run processed/skipped/failed totals plus `pending_total` across the cohort.

The retry selector reads all selected IDs before starting, so it is safe to use the live pending CSV as `--retry-failed-from` while the same file is refreshed during processing. Existing successful image IDs remain skipped and their measurements are not replaced. A cached completed case is reused only for the same frame policy; a different policy is re-prepared instead of silently reusing old-policy output.

To retry only the currently input-ready IDs, use the dated report's `retry_ready_scans.csv`. To attempt every still-pending ID, use `outputs/ADNI2_FBP_full_run/pending_failed_scans.csv`. Both commands need the same original --scans-dir, --metadata-csv, --tracer FBP, --frame-policy available-frames-no-timing and --output outputs/ADNI2_FBP_full_run arguments.

Unit interpretation source: [DICOM PET Units](https://dicom.nema.org/MEDICAL/Dicom/2021c/output/chtml/part03/sect_C.8.9.html): units refer to voxel values after RescaleSlope/RescaleIntercept; CNTS denotes counts and CPS counts/second. This supports the arithmetic conversion, not clinical validation of the complete workflow.
