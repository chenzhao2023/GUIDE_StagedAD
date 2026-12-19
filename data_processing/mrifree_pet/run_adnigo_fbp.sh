#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$project_dir/.venv/bin/python" -u "$project_dir/run_mrifree.py" \
  --scans-dir /media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNIGO/ADNIGO_AMY_PET/ADNI \
  --metadata-csv /media/aiyubali/26509040-2e72-4c61-b8a6-aae84980c600/dataset/AMY-PET/ADNIGO/ADNIGO_AMY_PET_paired_T1_MRI.csv \
  --tracer FBP \
  --output "$project_dir/outputs" \
  "$@"
