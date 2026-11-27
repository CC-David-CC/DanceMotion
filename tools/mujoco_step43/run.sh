#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test ! -L tools
test ! -e data/mujoco_step43
PY=tools/mujoco_step34/.venv/bin/python
test -x "$PY"
export PYTHONDONTWRITEBYTECODE=1
printf 'STEP43_SCHEDULE_PREFLIGHT_AND_INSTALL\n'
"$PY" -B -u tools/mujoco_step43/install.py --project . --apply
printf 'STEP43_NATIVE_CONTINUOUS_COORDINATION (one inherited loop; no rendering)\n'
"$PY" -B -u tools/mujoco_step43/coordinated_study.py --project .
