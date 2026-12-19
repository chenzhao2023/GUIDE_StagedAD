# External scan directory and metadata CSV

Input scans do not need to be copied into the project's `data/ADNI2` directory.

```bash
python run_mrifree.py \
  --scans-dir "/absolute/path/to/PET/ADNI" \
  --metadata-csv "/absolute/path/to/metadata.csv" \
  --check-only
```

Remove `--check-only` to process scans. Output still defaults to `outputs/av45_run_20261029_170957_056434/regional_measurements.csv`, with one complete scan row published at a time. `--output` selects a different output directory. Existing successful scans are skipped after identity checks. The source data and CSV are not moved or modified.

`--data-dir` remains available for the original layout. `--scans-dir` overrides the scan search location; `--metadata-csv` overrides automatic CSV discovery. Both may point outside the project. Do not combine them with the prepared-NIfTI `--manifest` interface.

Supported CSV schemas:

1. ADNI image export: `Image Data ID`, `Subject`, `Visit`, `Modality`, `Description`, `Acq Date`.
2. Project PET-MRI pair list: `pet_scan_id`, `subject_id`, `pet_visit`, `pet_description`, `pet_acquisition_date`. These map to the equivalent PET metadata fields. `DIAGNOSIS`, if present, is retained as source clinical metadata, not an inferred amyloid status. Repeated rows for one PET are collapsed only when their PET identity, description and diagnosis agree; conflicting records are rejected. MRI fields are retained in input provenance but are not used for MRI-free PET quantification.

Each unique PET ID must have exactly one matching image-ID directory under the supplied scan root. Missing directories, duplicate image-ID directories, or extra scan directories without metadata cause an explicit error. Supply the CSV matching the scan collection; the project's 18-scan pilot CSV does not describe the external 1,903-scan collection.

Scanner descriptions do not always contain the literal word `Raw`. CSV rows marked `Type=Original` (or `pet_type=Original`) may also enter the raw-DICOM audit. This does not bypass DICOM subject/date, correction, frame count, duration, or geometry checks. Processed/averaged images are not automatically treated as raw frames.

The current raw adapter supports four contiguous approximately five-minute frames. Explicit `Early` descriptions are rejected at scan audit; missing or ambiguous tracer descriptions are not guessed. Merely matching a PET to MRI within 180 days does not establish eligibility for this late-phase PET method.

The external ADNI2 pair CSV includes varied scanner descriptions and early acquisitions, so it should be audited before a large processing run. At implementation time, two descriptions did not identify a tracer (`PET Brain COR ADNI #3` and `Early 20 minutes - Iter(Brain M`); they need source verification. The new path options do not imply that all 1,903 scans passed DICOM/protocol audit.

PIB now selects the published Turku/MAGIA template automatically. Only the NAV4694 experimental candidate requires `--allow-experimental-templates`. Explicit overrides remain available via `--pib-template` and `--nav-template`; see PIB_NAV_TEMPLATE_CANDIDATES.md.
