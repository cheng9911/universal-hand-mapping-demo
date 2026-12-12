#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
w="${2:-/home/rocos/sia/universal-hand-mapping/work}"
x="${3:-/home/rocos/sia/dexscrew/assets/xhand_left/urdf/xhand_left.urdf}"
u="${4:-$w/continuous_external_v141_43_20261116/upstream/toporetarget/toporetarget/assets/wuji-description/hand/body/urdf/left.urdf}"
s="${5:-$(dirname "$w")/dex-urdf-main/robots/hands/shadow_hand/shadow_hand_left.urdf}"
python3 missing.py "$1" "$w" "$x" "$u" "$s"
