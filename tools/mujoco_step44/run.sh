#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step44"
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP44_CONTRACT_TESTS (reference and constructed traces; no native physics yet)'
"$PY" -B "$HERE/test_joint_timeline.py" --project "$ROOT"
"$PY" -B "$HERE/test_timeline_metrics.py" --project "$ROOT"
printf '%s\n' 'STEP44_CONTRACT_TESTS_PASS' 'STEP44_NATIVE_TORSO_TRIALS (same controller; no source replacement)'
"$PY" -u -B "$HERE/torso_study.py" --project "$ROOT" --output-name mujoco_step44
