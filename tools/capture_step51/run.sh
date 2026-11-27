#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/../.." && pwd)"
cd "$ROOT"
command -v python3 >/dev/null
command -v blender >/dev/null
test ! -L data
test ! -L tools
test ! -L scenes
test ! -L renders
python3 -B "$HERE/workflow.py" --project "$ROOT" --check-only
python3 -B "$HERE/install.py" --project "$ROOT" --apply
python3 -B "$HERE/workflow.py" --project "$ROOT"
