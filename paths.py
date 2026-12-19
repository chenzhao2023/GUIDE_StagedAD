"""Central path configuration for the GUIDE code.

Every script of the paper's pipeline takes its file locations from here, so the code runs from any
folder. Defaults are folders inside guide_code; each can be redirected with an environment variable:

  GUIDE_DATA         data root                        default  <guide_code>/data
  GUIDE_PACKAGES     model-ready packages             default  $GUIDE_DATA/mrifree_pet_packages
                     (set it to $GUIDE_DATA/synthetic to run everything on the synthetic test data)
  GUIDE_PROCESSED    feature tables ("Processed Data") default  $GUIDE_DATA/processed_data
  GUIDE_THESIS_DATA  thesis-era packages (not shipped) default  $GUIDE_DATA/thesis
  GUIDE_RUNS         all outputs: checkpoints, logs, results   default  <guide_code>/runs
  GUIDE_FIGURES      figures and LaTeX tables written by paper_figures/   default  $GUIDE_RUNS/figures
  GUIDE_PYTHON       Python used to launch sub-processes  default  the interpreter running the script

Outputs keep the layout of the original server: what was /app/training_log/<x> is $GUIDE_RUNS/<x>
(e.g. $GUIDE_RUNS/mrifree_pet/results for the journal results).

Scripts find this file with
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))
    import paths as P
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env(name, default):
    return Path(os.environ.get(name, str(default))).expanduser()


# ---------------------------------------------------------------- data
DATA = _env("GUIDE_DATA", ROOT / "data")
PACKAGES = _env("GUIDE_PACKAGES", DATA / "mrifree_pet_packages")
PROCESSED = _env("GUIDE_PROCESSED", DATA / "processed_data")
SYNTHETIC = DATA / "synthetic"
REFERENCE = DATA / "reference"                       # small reference files (search design, thesis table)
LHS_DESIGN = REFERENCE / "lhs_design.csv"            # the 250 random-search configurations (seed 42)
THESIS_TABLE_TEX = REFERENCE / "appendix_longtable_thesis.tex"
THESIS_DATA = _env("GUIDE_THESIS_DATA", DATA / "thesis")
THESIS_ADNI_TABLES = THESIS_DATA / "data_check_output_log"   # default data of --dataset adni


def package(cohort, tracer=False):
    """Model-ready package of a cohort; the paper uses the version without tracer one-hot."""
    return PACKAGES / (cohort if tracer else f"{cohort}_notracer")


# ---------------------------------------------------------------- outputs
RUNS = _env("GUIDE_RUNS", ROOT / "runs")
MRIFREE_RUNS = RUNS / "mrifree_pet"
FIGURES = _env("GUIDE_FIGURES", RUNS / "figures")
THESIS_FLOW = RUNS / "final_flow"                    # was /app/training_framework/final_flow (results, components)

# ---------------------------------------------------------------- code
DATA_LOADER = ROOT / "data_loader"
TRAINING = ROOT / "training"
JOURNAL = ROOT / "experiments" / "journal_mrifree"
GUIDE_MODEL = ROOT / "model" / "guide"               # final GUIDE model (was /app/model/UDD/v7)
BASELINES = ROOT / "model" / "baselines"
CLASSICAL_ML = ROOT / "model" / "baselines_not_in_paper" / "ClassicalML"   # helpers imported by the baselines
PAPER_FIGURES = ROOT / "paper_figures"
MODEL_HISTORY = ROOT / "history" / "guide_model_versions"
PYTHON = os.environ.get("GUIDE_PYTHON", sys.executable)


def model_version_dir(version):
    """Folder of a GUIDE model version: v7 is the final model, the others are kept in history/."""
    if version == "v7":
        return GUIDE_MODEL
    for name in (version, f"{version}_failed"):
        if (MODEL_HISTORY / name).is_dir():
            return MODEL_HISTORY / name
    raise FileNotFoundError(f"no model version {version!r} in {GUIDE_MODEL} or {MODEL_HISTORY}")


def add_code_paths():
    """Make data_loader, training and the journal experiment scripts importable."""
    for p in (JOURNAL, TRAINING, DATA_LOADER):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
