#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ ! -x work/dex_live_env/bin/python ]]; then
  echo 'Run bash scripts/setup_dex_live.sh first; see DEX_RETARGETING_L20.md.' >&2
  exit 1
fi
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  work/dex_live_env/bin/python -m live_control.run \
  --backend dex-retargeting \
  --dex-config configs/l20_left_dexpilot.yaml \
  --source realsense --serial 261722076543 \
  --landmark-space world --detection-mode static \
  --mapping configs/l20_left_sdk_angles_hardware_trial.yaml \
  --send-mode latest --response direct --speed 150 \
  --record "work/live_control_validation/dexpilot_rgb_20261109/session_$(date +%Y%m%d_%H%M%S)_$$.jsonl" \
  "$@"
