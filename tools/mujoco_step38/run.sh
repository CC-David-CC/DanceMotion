#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test ! -L tools
test ! -e data/mujoco_step38
PY=tools/mujoco_step34/.venv/bin/python
test -x "$PY"
export PYTHONDONTWRITEBYTECODE=1
printf 'STEP38_SHARED_RUNNER_PREFLIGHT_AND_INSTALL\n'
"$PY" -B -u tools/mujoco_step38/install.py --project . --apply
printf 'STEP38_NATIVE_MOVING_TARGET (accepted environment, no installation)\n'
"$PY" -B -u tools/mujoco_step38/moving_target_study.py --project .
