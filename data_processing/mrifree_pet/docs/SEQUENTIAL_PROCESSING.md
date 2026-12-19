# Sequential PET processing

Run from the MRI-Free_PET project with its virtual environment activated:

```bash
python -u run_mrifree.py \
  --scans-dir "/media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNI2/ADNI2_AMY_PET/ADNI" \
  --metadata-csv "/media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNI2/ADNI2_AMY_PET_paired_T1_MRI.csv" \
  --tracer FBP \
  --output outputs/av45_run_20261029_170957_056434
```

Each image ID is processed completely: input audit, frame preparation/motion correction, global and regional quantification, then atomic publication of one row to regional_measurements.csv. Results become available after each successful scan. Do not use --check-only for feature extraction.

A per-scan exception adds an attempt record immediately to failed_scans.csv in the output directory and continues to the next image ID. Columns: time_utc, image_id, subject_id, scan_date, tracer, stage, error. Detailed tracebacks remain in .internal/streaming/failures.jsonl. failed_scans.csv is an attempt history; an image may subsequently succeed or appear more than once after retries. On rerun, complete successful output rows are skipped and failed scans are retried. Progress totals for the current invocation are in .internal/streaming/progress.json.

Failures before individual processing (invalid cohort metadata, conflicting output identities/configuration, or an occupied output writer lock) stop the command. An unavailable disk or inability to persist audit records can also stop it. Start a single writer for each output folder.

Unsupported ECAT/Interfile, early-phase and invalid timing inputs remain rejected by the existing scientific input checks; this change does not make those inputs eligible. No source scan files are deleted. Existing running Python processes must finish or be stopped before starting the updated command; editing the code does not update code already loaded by a running process.
