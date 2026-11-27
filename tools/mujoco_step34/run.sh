#!/usr/bin/env bash
# Run from ~/Projects/DanceMotion after extraction into tools/mujoco_step34.
# Explicit dependency installation only into the new project-local environment.
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "$HERE" != "$ROOT/tools/mujoco_step34" ]]; then
    printf '%s\n' 'Run from the DanceMotion project root; extract into tools/mujoco_step34.' >&2
    exit 1
fi
if [[ -e "$HERE/.venv" || -L "$HERE/.venv" ]]; then
    printf '%s\n' 'Existing MuJoCo environment retained. Do not rerun setup; return the previous log.' >&2
    exit 1
fi
if [[ -e "$ROOT/data/mujoco_step34" || -L "$ROOT/data/mujoco_step34" ]]; then
    printf '%s\n' 'Existing Step 34 outputs retained. Return the existing report or failure log.' >&2
    exit 1
fi
command -v uv >/dev/null || { printf '%s\n' 'uv is not on PATH. Stop and return this output; do not install system packages.' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$HERE/.uv-cache"
export UV_PYTHON_DOWNLOADS=never

printf '%s\n' 'STEP34_CONTRACT_TESTS (standard library; no MuJoCo execution yet)'
python3 -u "$HERE/test_pose_bridge.py"

printf '%s\n' 'STEP34_CREATE_ISOLATED_ENVIRONMENT (existing python3; no system or Blender changes)'
uv --no-config venv --python "$(command -v python3)" "$HERE/.venv"

printf '%s\n' 'STEP34_INSTALL_MUJOCO (public PyPI; binary wheels only; pinned engine 3.14.0)'
uv --no-config pip install --python "$HERE/.venv/bin/python" \
  --index-url https://pypi.org/simple --only-binary :all: 'mujoco==3.14.0'

printf '%s\n' 'STEP34_NATIVE_POSE_BRIDGE (CPU kinematics; no rendering and no physics integration)'
"$HERE/.venv/bin/python" -u "$HERE/pose_bridge.py" \
  --project "$ROOT" \
  --source data/phrase_step33.json \
  --report data/phrase_step33_inspection_rechecked_report.json \
  --output-name mujoco_step34
