#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
folder=${1:-$PWD}
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
 --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv \
 --ro-bind "$PWD/track.py" /track.py --ro-bind "$PWD/../multijoint/observe.py" /observe.py --ro-bind "$PWD/../../pair_views.py" /pair_views.py \
 --ro-bind "$folder/carry/predictions.json" /predictions --ro-bind "$folder/calibration.json" /calibration \
 --setenv OPENBLAS_NUM_THREADS 1 /venv/bin/python /track.py /predictions /calibration > "$runtime/result"
cp "$runtime/result" "$folder/frozen.json"
