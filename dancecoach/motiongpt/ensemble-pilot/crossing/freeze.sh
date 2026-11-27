#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
for rig in dense sparse dense-gap perfect; do
  bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv --ro-bind "$PWD/../temporal-id/observe.py" /observe.py \
    --ro-bind "$PWD/../pair_views.py" /pair_views.py --ro-bind "$PWD/$rig-protocol.json" /protocol.json \
    --ro-bind "$PWD/$rig-inputs.json" /inputs.json --setenv OPENBLAS_NUM_THREADS 1 \
    /venv/bin/python /observe.py /inputs.json /protocol.json > "$runtime/result.json"
  cp "$runtime/result.json" "$rig-decisions.json"
done
