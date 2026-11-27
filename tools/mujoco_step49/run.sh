#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step49"
test ! -e "$ROOT/data/mujoco_step49_return.zip"
export PYTHONDONTWRITEBYTECODE=1
# Keep small dense linear algebra from oversubscribing the simulation process.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' 'STEP49_PREFLIGHT_AND_CONTROLLER_BOUNDARY'
"$PY" -u -B "$HERE/install.py" --project "$ROOT"
printf '%s\n' 'STEP49_INSTALLED_COLD_BINDING_AND_CONTRACTS'
"$PY" -u -B "$HERE/test_balance.py" --project "$ROOT"
printf '%s\n' 'STEP49_NATIVE_CONTROLLER_COMPARISON (same bend/model; full failed attempts retained)'
"$PY" -u -B "$HERE/balance_study.py" --project "$ROOT" --output-name mujoco_step49
