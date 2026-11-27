#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/../.." && pwd)"
cd "$ROOT"
command -v python3 >/dev/null
command -v blender >/dev/null
test ! -L data
test ! -L renders
test ! -e data/capture_step41
test ! -e renders/capture_step41
test ! -e data/capture_step41_return.zip
python3 -B "$HERE/install.py" --project "$ROOT" --apply
python3 -B "$HERE/prepare.py" --project "$ROOT"
echo 'STEP41_NATIVE_SEQUENCE (25 original samples x four cameras; same capture engine; no rebake)'
blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python tools/capture_step40/capture.py -- \
  --project "$ROOT" --schedule tools/capture_step41/schedule.json --output-name capture_step41
echo 'STEP41_INDEPENDENT_FILE_AND_TEMPORAL_VERIFICATION'
python3 -B tools/capture_step40/verify.py --project "$ROOT" --output-name capture_step41 --bundle
