#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
base_python="${UHM_LIVE_PYTHON:-$HOME/miniconda3/envs/uhm-live/bin/python}"
if [[ ! -x "$base_python" ]]; then
  echo 'Set UHM_LIVE_PYTHON to the existing uhm-live Python executable.' >&2
  exit 1
fi
if [[ ! -x work/dex_live_env/bin/python ]]; then
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "$base_python" -m venv --system-site-packages work/dex_live_env
fi
env -u PYTHONPATH PYTHONNOUSERSITE=1 work/dex_live_env/bin/python -m pip install -r requirements-dex-live.txt
env -u PYTHONPATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  work/dex_live_env/bin/python - <<'PY'
from live_control.mapping import ROOT
from live_control.hardware import G20Calibration
from live_control.dex_mapping import DexMotionMapper
calibration = G20Calibration(ROOT / 'configs/l20_left_sdk_angles_hardware_trial.yaml', require_decoder_assets=False)
mapper = DexMotionMapper(calibration.runtime_paths()['urdf'], calibration, response='direct')
print(f'dex-retargeting ready: {mapper.source_path}; {len(mapper.robot.active)} active L20 joints; no camera/CAN opened')
mapper.close()
PY
