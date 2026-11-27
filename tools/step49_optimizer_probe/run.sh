#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step49_optimizer_probe"
test ! -L "$ROOT/data/mujoco_step49_optimizer_probe"
test ! -e "$ROOT/data/mujoco_step49_optimizer_probe_return.zip"
test ! -L "$ROOT/data/mujoco_step49_optimizer_probe_return.zip"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' 'STEP49_OPTIMIZER_CAPTURE_CONTRACTS (no native simulation)'
"$PY" -u -B "$HERE/test_capture.py" --project "$ROOT"
printf '%s\n' 'STEP49_OPTIMIZER_CAPTURE_NATIVE (short original candidate prefix only; no source replacement)'
"$PY" -u -B "$HERE/capture_optimizer.py" --project "$ROOT"
