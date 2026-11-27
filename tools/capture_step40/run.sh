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
test -d src
echo 'STEP40_CONTRACT_TESTS (constructed fixtures; no native rendering yet)'
python3 -B "$HERE/test_capture.py" --project "$ROOT"
echo 'STEP40_NATIVE_CAPTURE (existing animation; twelve stills; no rebake)'
blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python "$HERE/capture.py" -- \
  --project "$ROOT" --frames 301,551,1101 --output-name capture_step40
echo 'STEP40_INDEPENDENT_FILE_AND_GEOMETRY_VERIFICATION'
python3 -B "$HERE/verify.py" --project "$ROOT" --output-name capture_step40 --bundle
