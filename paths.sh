# Shell counterpart of paths.py: source it from a script in guide_code (any depth) with
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f paths.sh ]; do cd ..; done; pwd)/paths.sh"
# Same environment variables and defaults as paths.py.
GUIDE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GUIDE_DATA=${GUIDE_DATA:-$GUIDE_ROOT/data}
GUIDE_PACKAGES=${GUIDE_PACKAGES:-$GUIDE_DATA/mrifree_pet_packages}
GUIDE_RUNS=${GUIDE_RUNS:-$GUIDE_ROOT/runs}
GUIDE_PYTHON=${GUIDE_PYTHON:-python3}
GUIDE_TRAINING=$GUIDE_ROOT/training
GUIDE_JOURNAL=$GUIDE_ROOT/experiments/journal_mrifree
GUIDE_BASELINES=$GUIDE_ROOT/model/baselines
export GUIDE_ROOT GUIDE_DATA GUIDE_PACKAGES GUIDE_RUNS GUIDE_PYTHON
