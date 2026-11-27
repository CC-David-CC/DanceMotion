#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step47"
test ! -e "$ROOT/data/mujoco_step47_return.zip"
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP47_COLD_STARTUP_CHECK (real shared-module binding; no native engine)'
"$PY" -u -B "$HERE/test_startup.py" --project "$ROOT"
printf '%s\n' 'STEP47_COLD_STARTUP_VERIFIED'
printf '%s\n' 'STEP47_CONTRACT_TESTS (constructed measurements and artificial-engine flow; no native fall yet)'
"$PY" -u -B "$HERE/test_fall_observation.py" --project "$ROOT"
printf '%s\n' 'STEP47_CONTRACT_TESTS_PASS'
printf '%s\n' 'STEP47_NATIVE_FIXED_HORIZON_OBSERVATION (same powered controller and 12-second reference; no source replacements)'
"$PY" -u -B "$HERE/fall_study.py" --project "$ROOT" --output-name mujoco_step47
