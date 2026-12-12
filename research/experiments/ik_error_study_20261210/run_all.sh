#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work="${2:?historical work directory required}"
pids=()
for h in linker inspire ability svh; do
  extra=()
  if [[ $h == inspire && -n ${3:-} ]]; then extra=(--urdf "$3"); fi
  python3 run_study.py "$1" "$h" --work "$work" "${extra[@]}" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
