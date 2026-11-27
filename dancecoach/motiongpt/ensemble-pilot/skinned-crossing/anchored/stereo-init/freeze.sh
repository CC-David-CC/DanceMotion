#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
extra=()
suffix=''
if [ "${1:-}" = --floor ]; then extra=(--floor); suffix=-floor; fi
for rig in original diagonal; do
    inputs="$PWD/.."
    if [ "$rig" = diagonal ]; then inputs="$inputs/placement"; fi
    bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
     --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv \
     --ro-bind "$PWD/observe_seed.py" /seed.py --ro-bind "$PWD/../track.py" /track.py --ro-bind "$PWD/../../multijoint/observe.py" /observe.py \
     --ro-bind "$PWD/../../../pair_views.py" /pair_views.py --ro-bind "$inputs/carry/predictions.json" /predictions \
     --ro-bind "$inputs/calibration.json" /calibration --setenv OPENBLAS_NUM_THREADS 1 /venv/bin/python /seed.py /predictions /calibration "${extra[@]}" > "$runtime/result"
    cp "$runtime/result" "$rig$suffix.json"
done
