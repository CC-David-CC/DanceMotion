#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd -P)"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PY="$ROOT/tools/mujoco_step34/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo 'STEP37_STOP: run from ~/Projects/DanceMotion with the accepted Step 34 environment.' >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
"$PY" -B -u "$HERE/install.py" --project "$ROOT" --apply
printf '\nSTEP37_NATIVE_SELF_CONTACT (existing MuJoCo environment; no installation)\n'
"$PY" -B -u "$HERE/qualify_self_contact.py" --project "$ROOT" --output-name mujoco_step37
