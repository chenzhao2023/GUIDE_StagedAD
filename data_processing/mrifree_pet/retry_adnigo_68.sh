#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$project_dir/run_adnigo_fbp.sh" \
  --retry-failed-from "$project_dir/outputs/retry_68_scans.csv" \
  --frame-policy available-frames-no-timing \
  --allow-unverified-native-inputs \
  --allow-unverified-metadata \
  "$@"
