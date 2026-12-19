# Software dependencies

Everything was run on x86_64 Linux (Rocky Linux 9.6) with an NVIDIA RTX 4090. The table lists every
piece of software the code calls, the version used for the paper, and where it comes from.

| Software | Version used | Needed for | How to get it |
|---|---|---|---|
| Python | 3.11.13 | all Python code | system package `python3.11` (Rocky 9) or python.org |
| Training environment (Python venv) | `requirements/train.txt` + PyTorch 1.13.1+cu117 | `data_loader/`, `model/`, `training/`, `experiments/`, `paper_figures/`, notebooks | see "Python environments" below |
| MRI-free PET environment (Python venv) | `requirements/pet.txt` (ANTsPy 0.6.3, numpy 2.3.5) | `data_processing/mrifree_pet/`, `data_processing/{nacc,oasis}/*mrifree*`, OASIS download scripts | see "Python environments" below |
| NVIDIA driver + CUDA | driver ≥ 515 (CUDA 11.7 runtime ships with the PyTorch wheel) | GPU training (optional; everything also runs on CPU) | nvidia.com |
| FreeSurfer | 8.2.0 (build `freesurfer-linux-rocky9_x86_64-8.2.0-20260314-d932c45`) | MRI features: `recon-all` → `aseg.stats`, `aparc.stats`; also called by PUP | official rpm, see "FreeSurfer" below |
| FreeSurfer license | personal `license.txt` | FreeSurfer and PUP | free registration at https://surfer.nmr.mgh.harvard.edu/registration.html; never share or commit it |
| PUP (PET Unified Pipeline) + 4dfp tools | PUP as distributed by Yi Su (BSD-style license), 4dfp from WashU NIL | thesis-era PET features (`petproc`) | sources in `third_party/pup/`, built by `third_party/pup/build_pup.sh` |
| dcm2niix | v1.0.20260724 | DICOM → NIfTI inside the MRI-free PET pipeline | binary bundled in `data_processing/mrifree_pet/tools/dcm2niix/` (license there) |
| MATLAB + SPM12 | any recent version | only the two early `.m` helpers in `data_processing/pup_freesurfer/` (Interfile conversion, PET coregistration); not used for the paper's features | mathworks.com, fil.ion.ucl.ac.uk/spm |

## Python environments

Two separate virtual environments are needed because the MRI-free PET pipeline requires numpy 2.x and
ANTsPy, while the training code was run with PyTorch 1.13.1, which needs numpy 1.x.

```bash
# training environment
python3.11 -m venv venv-train
venv-train/bin/pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
venv-train/bin/pip install -r requirements/train.txt
# optional: thesis-era radiomics / graph helpers in data_processing/utils/
venv-train/bin/pip install -r requirements/legacy_processing.txt

# MRI-free PET environment
python3.11 -m venv venv-pet
venv-pet/bin/pip install -r requirements/pet.txt
venv-pet/bin/pip install --no-deps -e data_processing/mrifree_pet
```

Run the experiment scripts with the training environment (`venv-train/bin/python ...`, or set
`GUIDE_PYTHON=venv-train/bin/python` for the shell scripts). On the original server the two environments
were `/app/.venv` and `/app/data/MRI-Free_PET/.venv_local`.

Check both environments and the whole pipeline at once with `tests/run_tests.sh` (see `DATA.md`, section "Testing").

## FreeSurfer

```bash
wget https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/8.2.0/freesurfer-Rocky9-8.2.0-1.x86_64.rpm
echo "b5bf7d80d2b4ff276d7ae2d549388c0c  freesurfer-Rocky9-8.2.0-1.x86_64.rpm" | md5sum -c -
sudo dnf install -y ./freesurfer-Rocky9-8.2.0-1.x86_64.rpm      # installs to /usr/local/freesurfer/8.2.0-1
export FREESURFER_HOME=/usr/local/freesurfer/8.2.0-1
export FS_LICENSE=/path/to/your/license.txt
source $FREESURFER_HOME/SetUpFreeSurfer.sh
```

All four cohorts of the journal version were processed with 8.2.0. FreeSurfer 7.x gives different
volumes (SynthSeg/SynthStrip, changed pial and entorhinal surfaces), so 7.x and 8.x outputs must not be
mixed. The thesis-era AIBL package (`aibl_pet_clinical_aseg_package/mri_aseg`) is FreeSurfer 7.4.1.
Batch scripts and the settings used: `data_processing/oasis/run_freesurfer.sh` (documented in
`data_processing/oasis/PIPELINE.md`, section "Next: FreeSurfer") and `data_processing/nacc/run_freesurfer_nacc.sh`.
recon-all 8.x needs up to about 24 GB RAM per subject on CPU (SynthSeg step) and about 30 min per subject.

## PUP and the 4dfp tools

PUP expects to live in `/app` (`/app/scripts`, `/app/4dfp/release`, `/app/src`, `/app/ROIs`,
`/app/FreeSurferColorLUT.txt`). System packages needed to build it (Rocky 9; enable the CRB repository):
`gcc gcc-gfortran make autoconf automake libtool tcsh bc dos2unix perl gawk libtirpc-devel libX11-devel libXt-devel`.

```bash
sudo dnf config-manager --set-enabled crb
sudo dnf install -y gcc gcc-gfortran make autoconf automake libtool tcsh bc dos2unix perl gawk \
                    libtirpc-devel libX11-devel libXt-devel
cp -a third_party/pup/. /app/
bash /app/build_pup.sh            # ends with "required programs present: 61/61"
export PATH=/app/scripts:/app/4dfp/release:/app/src:$PATH
```

`build_pup.sh` fixes problems of the original build script that otherwise leave PUP unusable with
current compilers (details in its comments):

- `make_nil-tools.csh` moves the Makefile and headers of `src/` into `4dfp/release`, so the seven PUP
  programs of `src/` (`PreprocessRSFtest2`, `fs2brain`, `rsfroieval2`, ...) are never built;
- current gfortran rejects the legacy hexadecimal constants (`'7fffffff'x`) of several 4dfp Fortran
  files, so `imgreg_4dfp` and `t4imgs_4dfp` are not built and `petproc` fails at motion correction;
- `C2T_4dfp` and the ECAT tools (`ecat_header`, `ecatto4dfp`, need libecat7 + libtirpc) are not built.

`third_party/pup/REQUIRED_PROGRAMS.txt` lists the 61 programs that must exist afterwards. A PUP run is
configured by a `.param` file; `data_processing/pup_freesurfer/example_params/` has the ones used
(`pet.param` for DICOM, `petI<image_id>.param` for ECAT, `petI<image_id>.param` for Siemens HRRT), and
`data_processing/pup_freesurfer/PUP_container_setup.md` describes the original container setup.

## Paths

The paper's pipeline (data loader, GUIDE model, `training/`, the 8 baselines, `experiments/journal_mrifree/`,
`paper_figures/`, `data_processing/build_mrifree_packages.py`) takes every file location from
`paths.py` (Python) and `paths.sh` (shell scripts). By default everything is inside this folder:

| What | Default | Environment variable |
|---|---|---|
| data root | `data/` | `GUIDE_DATA` |
| model-ready packages read by all experiments | `data/mrifree_pet_packages/` | `GUIDE_PACKAGES` (set to `data/synthetic` for the test data) |
| feature tables read by `build_mrifree_packages.py` | `data/processed_data/` | `GUIDE_PROCESSED` |
| all outputs (checkpoints, logs, results) | `runs/` (layout of the former `/app/training_log`, e.g. `runs/mrifree_pet/results`) | `GUIDE_RUNS` |
| figures and LaTeX tables of `paper_figures/` | `runs/figures/` | `GUIDE_FIGURES` |
| Python used to start sub-processes | the interpreter running the script (`python3` in shell scripts) | `GUIDE_PYTHON` |
| thesis-era packages (not shipped) | `data/thesis/` | `GUIDE_THESIS_DATA` |

Example: `GUIDE_PYTHON=/path/to/venv-train/bin/python bash experiments/journal_mrifree/run_mrifree_pet_pipeline.sh`.

Code that still uses the absolute paths of the original server (`/app/...`): the raw-data processing
scripts of `data_processing/` (they point at the raw downloads, FreeSurfer outputs and the PET environment;
their own READMEs describe the folders), the thesis-era scripts in `experiments/thesis/`,
`experiments/early_exploration/` and `history/`, and PUP (`third_party/pup`, which must be installed in
`/app`). `FILE_ORIGINS.tsv` gives the original path of every file; the files listed above were changed only
in their paths.
