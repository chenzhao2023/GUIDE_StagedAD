# Data

## 0. What is in `data/` and where things go

The public code contains only `data/reference/` and `data/synthetic/`. The cohort-derived folders
`data/mrifree_pet_packages/` and `data/processed_data/` come from ADNI, AIBL, NACC and OASIS-3 and may only be
used by people approved for all four cohorts under their data use agreements; they are excluded by
`.gitignore` and must never be published. Approved users rebuild them from the cohort data (sections 1-2) or
place a copy obtained within their approved group at the paths below.

| Folder | Size | Content | Used by |
|---|---|---|---|
| `data/mrifree_pet_packages/` | 88 MB | the model-ready packages of the paper: `<cohort>_notracer/` (used in the paper) and `<cohort>/` (with tracer one-hot, used only by the tracer test) for adni, aibl, nacc, oasis; `README.md` lists every removed column and the leakage fixes | every experiment (`paths.PACKAGES`) |
| `data/processed_data/` | 84 MB | the feature tables the packages are built from: `PET/<cohort>/measurements.csv` (MRI-free PET regional SUVR), `MRI/<cohort>/mri_features.csv` (FreeSurfer 8.2.0 aseg + aparc statistics), `Clinical/<cohort>/clinical.csv`, `Labels/<cohort>_Diagnosis.csv`; cohorts ADNIGO, ADNI2, ADNI3, ADNI4, AIBL, NACC, OASIS(3) | `data_processing/build_mrifree_packages.py`, which rebuilds `data/mrifree_pet_packages/` byte for byte |
| `data/reference/` | 40 KB | `lhs_design.csv` (the 250 random-search configurations; `training/make_lhs_design.py` regenerates it identically) and `appendix_longtable_thesis.tex` (the thesis results table, compared against by `compare_mrifree_ranks_vs_thesis.py`) | random search, rank comparison |
| `data/synthetic/` | 12 MB | random data in exactly the package format (same columns and feature counts as the real packages), no participant information; made by `tests/make_synthetic_data.py` | `tests/run_tests.sh` |
| `runs/` (created on first run) | | all outputs: checkpoints, gates, baselines, logs, `runs/mrifree_pet/results/` (tables), `runs/figures/` | |

Not included: the raw images and FreeSurfer / PET pipeline outputs (several TB; see sections 1 and 2),
the journal results (they are reproduced by rerunning the experiments), and the thesis-era packages
(section 4). To use data stored elsewhere, set the environment variables of `paths.py` (`DEPENDENCIES.md`,
section "Paths") instead of copying it here.

**Rerunning the journal experiments** (training environment active, from the `guide_code` folder):

```bash
bash experiments/journal_mrifree/run_mrifree_pet_pipeline.sh          # GUIDE, gates, 8 baselines, gate sweep, ablation
python experiments/journal_mrifree/summarize_mrifree_pet_pipeline.py  # tables -> runs/mrifree_pet/results/
python experiments/journal_mrifree/run_gridsearch_udd_mrifree.py      # random search (5,020 runs; long)
python experiments/journal_mrifree/summarize_gridsearch_udd_mrifree.py
python paper_figures/make_gate_curves_mrifree.py                      # figures -> runs/figures/
python paper_figures/make_appendix_longtable_mrifree.py
python experiments/journal_mrifree/plot_search_space_mrifree.py
```

## Testing

`tests/run_tests.sh` runs every step of the journal experiments on `data/synthetic` with 1-2 epochs in a
temporary folder (deleted afterwards): data splits for 4 cohorts x 4 tasks x 5 folds, GUIDE training,
gates, gate sweep, CVAE/zero/mask ablation, five random-search configurations, the 8 baselines, and both
summary scripts; with `GUIDE_PET_PYTHON` set it also runs the 174 tests of the MRI-free PET pipeline.

```bash
GUIDE_PYTHON=venv-train/bin/python GUIDE_PET_PYTHON=venv-pet/bin/python bash tests/run_tests.sh
```

The last line is `ALL TESTS PASSED`. The same smoke test on the real packages:
`python experiments/journal_mrifree/smoke_test_mrifree_pipeline.py --out /tmp/smoke`.

## 1. Sources

| Cohort | What was used | Where to apply / download | Version used |
|---|---|---|---|
| ADNI (ADNI-GO, 2, 3, 4) | raw amyloid PET (FBP, FBB), T1 MRI, clinical tables, diagnoses | LONI Image and Data Archive, https://adni.loni.usc.edu | downloaded from February 2025 |
| AIBL | raw amyloid PET (PiB, FBP), T1 MRI, clinical tables | LONI IDA (AIBL project), https://aibl.org.au | non-imaging release of 1 June 2018; images downloaded March 2026 |
| NACC | SCAN amyloid PET (PiB, FBB, FBP) and T1 MRI, 2021-2025; clinical data | NACC, https://naccdata.org (SCAN imaging; clinical: ADSP-PHC Return-to-Cohort, December 2024 release, ng00067.v15) | images 2021-01 to 2025-05 |
| OASIS-3 | raw amyloid PET (PiB, AV45) as BIDS NIfTI, raw T1w MRI, clinical (UDS) tables | NITRC / XNAT Central, https://sites.wustl.edu/oasisbrains | downloaded October 2026 with `data_processing/oasis/download_raw.py` |

Using NACC data requires submitting the manuscript to NACC before journal submission
(https://naccdata.org/publish-with-nacc-data).

## 2. Processing chain and where each step's output lives

```
raw PET ──► MRI-free PET pipeline ──► regional SUVR ─┐
raw T1  ──► FreeSurfer 8.2.0 recon-all ──► aseg/aparc stats ─┼─► "Processed Data" tables ─► build_mrifree_packages.py ─► packages ─► experiments ─► results
clinical tables, diagnoses ──► per-cohort clinical scripts ──┘
```

| Step | Code | Input (path on the original server) | Output |
|---|---|---|---|
| OASIS-3 cohort and download | `data_processing/oasis/` (`build_cohort.py`, `download_raw.py`, `verify_download.py`, `probe_clinical.py`, `build_clinical.py`); runbook `PIPELINE.md` | NITRC account (`$NITRC_USER`) | `/app/data/oasis_data/oasis_dl/{pet,mri,clinical,cohort}` |
| NACC PET unzip, clinical tables | `data_processing/nacc/unzip_nacc_pet.sh`, `build_clinical_nacc.py`; description `data_processing/nacc/README.md` | `/app/data/nacc_data/nacc_dl/{NACC_PET_ZIP,NACC_MRI,nacc_clinical}` | `nacc_dl/NACC_PET/`, `nacc_dl/nacc_clinical/Clinical_sorted/` |
| FreeSurfer | `data_processing/oasis/run_freesurfer.sh`, `build_freesurfer_jobs.py`, `select_cn_subset.py`; `data_processing/nacc/run_freesurfer_nacc.sh` | T1 MRI | `/app/data/{oasis,nacc}_data/fs/<MRI id>/` (about 430 MB per subject) |
| MRI-free PET | `data_processing/mrifree_pet/` (package; `run_mrifree.py`, `run_regional.py`, `run_biomarkers.py`); adapters `data_processing/oasis/build_mrifree_inputs_oasis.py`, `data_processing/nacc/build_mrifree_inputs_nacc.py`, batch runner `data_processing/oasis/run_mrifree_batch.py` | raw PET (ADNI/AIBL DICOM, NACC DICOM, OASIS NIfTI) | `/app/data/{oasis,nacc}_data/mrifree_pet/{prepared,results}`; templates and atlas in `data_processing/mrifree_pet/assets/` (sources in its `README.md`) |
| Feature tables ("Processed Data") | produced outside this code base from the two outputs above and the clinical tables | | `data/processed_data/` (`paths.PROCESSED`; on the server `/app/data/Processed Data/Processed Data/Processed Data`) |
| Model-ready packages | `data_processing/build_mrifree_packages.py`; removed columns and leakage fixes in `data/mrifree_pet_packages/README.md` | `data/processed_data` | `data/mrifree_pet_packages/` (`paths.PACKAGES`) |
| Experiments, tables, figures | `experiments/journal_mrifree/`, `training/`, `paper_figures/` (see `README.md`) | packages | `runs/mrifree_pet/` (checkpoints, gates, baselines, `results/`) |

## 3. The model-ready package format

`data_loader/dataloader.py` reads a package with `--dataset table --data_dir <package>`. Each package folder holds:

| File | Content |
|---|---|
| `samples.csv` | one row per PET scan (sample): `subject`, `visit`, `pet_id`, `mri_id`, `tracer`, `DIAGNOSIS` (CN / MCI / AD), then all clinical, MRI and PET feature columns |
| `feature_columns.json` | which columns are `clinical`, `mri`, `pet`, and the names of the subject, visit and label columns |
| `dropped_columns.json` | every removed column with its reason |
| `stats.json` | sample, subject, diagnosis and tracer counts, feature counts, missing fractions |

Sizes (`_notracer`): ADNI 3,994 samples / 2,066 subjects, AIBL 381 / 305, NACC 521 / 500, OASIS-3 630 / 546;
features: clinical 14 / 25 / 83 / 19, MRI 849, PET 161 (regional SUVR). A synthetic package in this format
(random values, correct structure) is enough to run every training and evaluation script end to end.

## 4. Thesis-era data (not used by the journal version, not included)

The thesis results used older packages, still read by `experiments/thesis/` and by `--dataset adni|aibl|oasis`
in `data_loader/dataloader.py`. Put them in `data/thesis/` (`GUIDE_THESIS_DATA`) under the names below to use
those options; on the original server they were at:

| Path | Content |
|---|---|
| `/app/adni_pet_clinical_aseg_package/` | ADNI: PUP SUVR (`pet_features_clean.csv`), clinical, mapping, FreeSurfer `aseg.stats` per MRI (`mri_aseg_stats/`); `README.txt` inside |
| `/app/aibl_pet_clinical_aseg_package/` | AIBL: same layout, FreeSurfer 7.4.1 `aseg.stats` in `mri_aseg/freesurfer/`, tracer per sample |
| `/app/oasis_pet_clinical_aseg_package/` | OASIS-3: OASIS's own PUP and FreeSurfer outputs (`mri_features_clean.csv`), clinical, mapping |
| `/app/data_loader/data_check_output_log/` | older ADNI tables (default of `--dataset adni`) |
| `/app/training_framework/final_flow/results/` | thesis results, read by `paper_figures/make_gate_curves.py` and `make_appendix_longtable.py` |

The PET features of these packages come from PUP (`third_party/pup`, `data_processing/pup_freesurfer/`),
the ADNI/AIBL processing notebooks are in `data_processing/adni/` and `data_processing/aibl/`.

## 5. Files with subject identifiers

Some scripts read lists that contain cohort identifiers; they are not part of this folder and must be
rebuilt from the cohort downloads: `nacc_pet_include.txt` and `exclude_mri.tsv` (NACC), `lists/*.csv` and
`exclude_pet.txt` (OASIS-3, produced by `build_cohort.py` / documented in `data_processing/oasis/README.md`).
