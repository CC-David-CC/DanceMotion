#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step50"
test ! -e "$ROOT/data/mujoco_step50_return.zip"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' 'STEP50_PREFLIGHT_AND_REFERENCE_CLOCK'
"$PY" -u -B "$HERE/install.py" --project "$ROOT" --apply
printf '%s\n' 'STEP50_INSTALLED_COLD_BINDING'
"$PY" -u -B "$HERE/test_whole_body.py" --project "$ROOT" --cold-only
printf '%s\n' 'STEP50_NATIVE_WHOLE_BODY_COMPARISON (one unchanged support-aware policy)'
"$PY" -u -B "$HERE/whole_study.py" --project "$ROOT" --output-name mujoco_step50
