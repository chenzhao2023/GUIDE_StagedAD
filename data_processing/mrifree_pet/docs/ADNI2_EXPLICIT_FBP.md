# Explicit FBP for the external ADNI2 dataset

The user identified this collection as FBP. Descriptions such as `PET Brain COR ADNI #3` do not independently identify a tracer. `--tracer FBP` records the explicit dataset declaration instead of guessing from an uninformative description. Existing recognized FBB, PIB, NAV, FDG or tau descriptions still conflict with FBP and are rejected.

```bash
python run_mrifree.py \
  --scans-dir "/media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNI2/ADNI2_AMY_PET/ADNI" \
  --metadata-csv "/media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNI2/ADNI2_AMY_PET_paired_T1_MRI.csv" \
  --tracer FBP \
  --check-only
```

Remove `--check-only` to process the eligible scans. FBP uses the existing rPOP FBP config and template; no experimental PIB/NAV flag is required. This does not change the source CSV or files. Each audited input records `tracer_selection=user_declared` in preparation provenance. With no `--tracer`, description-based identification remains strict.

All 1,903 unique IDs can now be discovered as user-declared FBP. That is not a claim that all are eligible: early acquisitions are rejected and DICOM frame, duration, subject, date, quantitative correction and geometry checks remain enforced. Check-only reports per-scan failures; it does not create PET measurements. Processing publishes only successfully completed global+regional rows and records failures separately.
