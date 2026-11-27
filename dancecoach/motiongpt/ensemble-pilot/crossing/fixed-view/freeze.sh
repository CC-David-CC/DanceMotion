#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
for mode in dense sparse perfect; do
  bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv --ro-bind "$PWD/observe.py" /observe.py \
    --ro-bind "$PWD/../../pair_views.py" /pair_views.py --ro-bind "$PWD/protocol.json" /rule.json \
    --ro-bind "$PWD/../$mode-inputs.json" /inputs.json --ro-bind "$PWD/../$mode-decisions.json" /stereo.json \
    --setenv OPENBLAS_NUM_THREADS 1 /venv/bin/python /observe.py /inputs.json /stereo.json /rule.json > "$runtime/result.json"
  cp "$runtime/result.json" "$mode-decisions.json"
done
