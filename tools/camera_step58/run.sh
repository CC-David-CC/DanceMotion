#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
python3 -B "$here/dm58_workflow.py" --project "$PWD"
