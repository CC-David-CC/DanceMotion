#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY"
test -d "$ROOT/data"
test ! -L "$ROOT/data"
test ! -e "$ROOT/data/mujoco_step45"
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP45_OBSERVATION_PREFLIGHT_AND_INSTALL'
"$PY" -u -B "$HERE/install.py" --project "$ROOT" --apply
printf '%s\n' 'STEP45_NATIVE_COMBINED_TRIALS (same body/controller; no rendering or dependency installation)'
"$PY" -u -B "$HERE/combined_study.py" --project "$ROOT" --output-name mujoco_step45
