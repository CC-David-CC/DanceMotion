#!/usr/bin/env bash
# No package installation, network access, source edits or Blender operations.
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "$HERE" != "$ROOT/tools/mujoco_step35" ]]; then
  echo 'Run from the DanceMotion project root; extract into tools/mujoco_step35.' >&2
  exit 1
fi
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo 'The accepted Step 34 environment is missing. Do not create another environment.' >&2
  exit 1
fi
if [[ -e "$ROOT/data/mujoco_step35" || -L "$ROOT/data/mujoco_step35" ]]; then
  echo 'Existing Step 35 outputs retained. Return their report/failure log instead of rerunning setup.' >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP35_PROFILE_CONTRACT_TESTS (no MuJoCo execution)'
python3 -u "$HERE/test_physical_profile.py" --project "$ROOT"
printf '%s\n' 'STEP35_NATIVE_QUALIFICATION (reuse Step 34 environment; no installation)'
"$PY" -u "$HERE/qualify.py" --project "$ROOT"
