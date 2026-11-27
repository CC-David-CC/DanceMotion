#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test -f "$ROOT/data/step49_runner_installation.json"
test ! -e "$ROOT/data/mujoco_step49_r2"
test ! -e "$ROOT/data/mujoco_step49_r2_return.zip"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' 'STEP49_R2_SQUARE_ROOT_NUMERICAL_TESTS (captured real problem; no physics yet)'
"$PY" -u -B "$HERE/test_square_root.py"
printf '%s\n' 'STEP49_R2_POLICY_AND_SHARED_RUNNER_TESTS (constructed engine; no balance claim)'
"$PY" -u -B "$HERE/test_balance.py" --project "$ROOT"
printf '%s\n' 'STEP49_R2_NATIVE_CONTROLLER_COMPARISON (unchanged objective/model; new numerical method)'
"$PY" -u -B "$HERE/balance_study.py" --project "$ROOT" --output-name mujoco_step49_r2
