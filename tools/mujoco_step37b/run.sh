#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
test -x "$PY" || { echo 'Use the existing Step 34 MuJoCo environment; do not install another one.' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
printf '\nSTEP37B_CONTRACT_TESTS (including artificial model arrays; no native physics yet)\n'
"$PY" -B -u "$HERE/test_contact_response.py" --project "$ROOT"
printf '\nSTEP37B_NATIVE_RESPONSE_STUDY (shared integrator; no source installation)\n'
"$PY" -B -u "$HERE/contact_response_study.py" --project "$ROOT" --output-name mujoco_step37b
