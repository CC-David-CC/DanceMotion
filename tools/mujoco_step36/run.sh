#!/usr/bin/env bash
# Reuse the accepted environment. No installation, network, source changes or Blender.
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "$HERE" != "$ROOT/tools/mujoco_step36" ]]; then
    echo 'Run from DanceMotion; extract the package into tools/mujoco_step36.' >&2
    exit 1
fi
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    echo 'Accepted Step 34 environment is missing. Do not create another environment.' >&2
    exit 1
fi
if [[ -e "$ROOT/data/mujoco_step36" || -L "$ROOT/data/mujoco_step36" ]]; then
    echo 'Step 36 outputs already exist. Preserve them; return report/failure and log.' >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'STEP36_CONTRACT_TESTS (standard library; not native engine evidence)'
python3 -u "$HERE/test_posture.py" --project "$ROOT"
printf '%s\n' 'STEP36_NATIVE_ACTUATION_AND_HOLD (existing environment; no installation)'
"$PY" -u "$HERE/experiment.py" --project "$ROOT"
