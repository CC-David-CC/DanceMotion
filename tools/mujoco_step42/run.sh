#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test ! -L tools
test ! -e data/mujoco_step42
PY=tools/mujoco_step34/.venv/bin/python
test -x "$PY"
export PYTHONDONTWRITEBYTECODE=1
printf 'STEP42_REFERENCE_PREFLIGHT_AND_INSTALL\n'
"$PY" -B -u tools/mujoco_step42/install.py --project . --apply
printf 'STEP42_NATIVE_ASYMMETRIC_TRIALS (same engine/controller; no rendering)\n'
"$PY" -B -u tools/mujoco_step42/asymmetric_study.py --project .
