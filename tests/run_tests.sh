#!/bin/bash
# End-to-end test of the code on the synthetic data (no cohort data needed). Run from anywhere:
#   bash tests/run_tests.sh
# Environment (see DEPENDENCIES.md):
#   GUIDE_PYTHON      training-environment python   (default: python3)
#   GUIDE_PET_PYTHON  MRI-free PET environment python (default: skip the PET pipeline tests)
#   WORKERS           parallel jobs (default 4)
# Every step of the journal experiments runs with 1-2 epochs into a temporary folder, which is deleted
# at the end: data splits, GUIDE training, gates, gate sweep and CVAE/zero/mask ablation, random search,
# the 8 baselines, and both summary scripts. The last line is "ALL TESTS PASSED" or "SOME TESTS FAILED".
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f paths.sh ]; do cd ..; done; pwd)/paths.sh"
set -u
export GUIDE_PACKAGES=$GUIDE_DATA/synthetic
[ -f "$GUIDE_PACKAGES/adni_notracer/samples.csv" ] || "$GUIDE_PYTHON" "$GUIDE_ROOT/tests/make_synthetic_data.py"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

echo "== journal pipeline on synthetic data (python: $GUIDE_PYTHON)"
"$GUIDE_PYTHON" "$GUIDE_JOURNAL/smoke_test_mrifree_pipeline.py" --out "$TMP/smoke" --workers "${WORKERS:-4}" \
  | tee "$TMP/smoke.txt"
grep -q "SMOKE DONE: .* 0 failed" "$TMP/smoke.txt" || { fail=1; for l in $(grep -o "log: \S*" "$TMP/smoke.txt" | cut -d' ' -f2); do echo "---- $l"; tail -20 "$l"; done; }

if [ -n "${GUIDE_PET_PYTHON:-}" ]; then
  echo "== MRI-free PET pipeline tests (python: $GUIDE_PET_PYTHON)"
  ( cd "$GUIDE_ROOT/data_processing/mrifree_pet" && "$GUIDE_PET_PYTHON" -m pytest -q -p no:cacheprovider ) || fail=1
else
  echo "== MRI-free PET pipeline tests skipped (set GUIDE_PET_PYTHON to run them)"
fi

[ $fail -eq 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED"
exit $fail
