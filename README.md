# GUIDE

Code for **GUIDE: Uncertainty-gated Evidential Learning for Cost-aware Multimodal Alzheimer's Disease Diagnosis**.

GUIDE diagnoses Alzheimer's disease (CN / MCI / AD) in stages: it starts from clinical variables and decides,
subject by subject, whether to acquire MRI and then PET. A single evidential classifier combines the
modalities through Global Joint Cross-Attention and Dempster-Shafer fusion, so it can predict from any
subset of modalities without retraining; two learned acquisition gates use its uncertainty to decide whether
the next scan is worth acquiring, and a jointly trained conditional VAE generates the features of scans that
were not acquired. The experiments use ADNI, AIBL, NACC and OASIS-3 with subject-level five-fold
cross-validation and compare GUIDE with eight tabular and multimodal baselines.

## Contents

```
├── model/guide/                GUIDE: tabular tokenizer, GJCA, evidential heads, Dempster-Shafer fusion, CVAE
├── model/baselines/            the 8 baselines of the paper (MLP, ResNet-MLP, SNN, TabNet, 3MT, mmFormer,
│                               FCN+MLP, EDL Referral); PUBLISHED_BASELINES.md describes the adaptations
├── training/                   training (classifier + CVAE jointly), acquisition gates, staged inference,
│                               gate sweep, missing-modality ablation, random-search design; docs/
├── data_loader/                feature tables -> PyTorch datasets, subject-level 5-fold cross-validation
├── experiments/journal_mrifree/  scripts that produce every result of the paper, and their summaries
├── paper_figures/              figures and the appendix table of the paper
├── data_processing/            from raw images to feature tables:
│   ├── mrifree_pet/            MRI-free amyloid PET pipeline (registration to tracer-specific MNI152
│   │                           templates, regional SUVR in a Desikan-Killiany atlas), with tests
│   ├── adni/ aibl/ nacc/ oasis/  cohort selection, downloads, clinical tables, PET-MRI pairing, FreeSurfer batches
│   ├── pup_freesurfer/         PUP and FreeSurfer batch scripts and example parameter files
│   └── build_mrifree_packages.py  feature tables -> model-ready packages (column removal, leakage fixes)
├── third_party/pup/            PET Unified Pipeline + 4dfp tools (sources) and build_pup.sh
├── tests/                      end-to-end test on synthetic data
├── data/                       reference files and synthetic data; place the cohort data here (DATA.md)
├── requirements/               pinned Python packages
├── experiments/thesis/, experiments/early_exploration/, model/baselines_not_in_paper/, history/
│                               earlier experiments and model versions (v1-v13), kept for reference
├── paths.py, paths.sh          all file locations, configurable with environment variables
├── DEPENDENCIES.md             software, versions and installation
└── DATA.md                     data access, processing chain, package format, testing
```

## Installation

Python 3.11 and two virtual environments: one for training (PyTorch 1.13.1, numpy 1.x) and one for the
MRI-free PET pipeline (ANTsPy, numpy 2.x). Processing raw images additionally needs FreeSurfer 8.2.0, and
the older PET features need PUP. Step-by-step instructions and the exact versions are in
[DEPENDENCIES.md](DEPENDENCIES.md).

```bash
python3.11 -m venv venv-train
venv-train/bin/pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
venv-train/bin/pip install -r requirements/train.txt
```

## Quick test (no cohort data needed)

```bash
GUIDE_PYTHON=venv-train/bin/python bash tests/run_tests.sh
```

This runs every step of the experiments for one or two epochs on synthetic data with the format of the real
data (about 2 minutes on a GPU) and ends with `ALL TESTS PASSED`.

## Data

The cohort data cannot be redistributed. ADNI, AIBL, NACC and OASIS-3 are available to registered
researchers from the cohorts themselves; [DATA.md](DATA.md) lists the sources and versions, the processing
chain from raw images to the model-ready packages, the package format, and where to put the files
(`data/mrifree_pet_packages/<cohort>_notracer/` by default, or any folder given by `GUIDE_PACKAGES`).

## Reproducing the results

With the packages in place and the training environment active:

```bash
bash experiments/journal_mrifree/run_mrifree_pet_pipeline.sh          # GUIDE, gates, 8 baselines, gate sweep, ablation
python experiments/journal_mrifree/summarize_mrifree_pet_pipeline.py  # result tables
python experiments/journal_mrifree/run_gridsearch_udd_mrifree.py      # hyperparameter random search (250 configurations)
python experiments/journal_mrifree/summarize_gridsearch_udd_mrifree.py
python paper_figures/make_gate_curves_mrifree.py                      # figures
python paper_figures/make_appendix_longtable_mrifree.py
python experiments/journal_mrifree/plot_search_space_mrifree.py
```

Outputs go to `runs/` (results tables in `runs/mrifree_pet/results/`, figures in `runs/figures/`). The
pipeline script skips finished work and can be restarted. Locations can be changed with environment
variables (`GUIDE_PACKAGES`, `GUIDE_RUNS`, `GUIDE_PYTHON`, ...; see `paths.py`).

## Citation

The citation will be added when the paper is published.

## Acknowledgments

Data used in this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI), the
Australian Imaging Biomarkers and Lifestyle flagship study of ageing (AIBL), the National Alzheimer's
Coordinating Center (NACC) and the Open Access Series of Imaging Studies (OASIS-3); the full
acknowledgments are given in the paper. `third_party/pup` contains the PET Unified Pipeline by Yi Su and
the 4dfp tools of the Neuroimaging Laboratory, Washington University in St. Louis, under their own license
(`third_party/pup/LICENSE`).

## License

The code is licensed for **non-commercial research use only** (`LICENSE`): you may use and modify it for
your own research, but you may not use it commercially or redistribute it, or modified versions of it, to
third parties without written permission; please cite the paper. Third-party components keep their own licenses:
PUP and the 4dfp tools (`third_party/pup/LICENSE`), the bundled dcm2niix binary
(`data_processing/mrifree_pet/tools/dcm2niix/license.txt`), and the templates and masks in
`data_processing/mrifree_pet/assets/` (sources and licenses in its `README.md`; the rPOP florbetapir template
is CC BY-NC-SA 4.0). The software is a research tool, not for clinical use. The cohort data are not covered by this license; they are governed by the data use
agreements of ADNI, AIBL, NACC and OASIS-3.
