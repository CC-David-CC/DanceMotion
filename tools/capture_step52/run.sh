#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
python3 -B "$HERE/workflow.py" smoke --project "$PWD" --check-only "$@"
python3 -B "$HERE/install.py" --project "$PWD" --apply
python3 -B "$HERE/workflow.py" smoke --project "$PWD" "$@"
