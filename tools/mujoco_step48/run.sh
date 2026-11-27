#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step48"
test ! -e "$ROOT/data/mujoco_step48_return.zip"
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP48_CONTRACT_AND_COLD_START_TESTS (no native engine)'
"$PY" -u -B "$HERE/test_support_loads.py" --project "$ROOT"
printf '%s\n' 'STEP48_CONTRACT_TESTS_PASS'
printf '%s\n' 'STEP48_NATIVE_SUPPORT_LOAD_PROBE (private scratch states; zero simulation steps)'
"$PY" -u -B "$HERE/support_probe.py" --project "$ROOT" --output-name mujoco_step48
