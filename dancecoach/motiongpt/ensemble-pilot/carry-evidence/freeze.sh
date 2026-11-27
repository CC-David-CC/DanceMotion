#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
for sample in travel orbit; do
    if [ "$sample" = travel ]; then
        inputs=../travel/inputs.json; decisions=../travel/fixed.json
    else
        inputs=../crossing/dense-inputs.json; decisions=../crossing/fixed-view/dense-decisions.json
    fi
    bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv --ro-bind "$PWD/observe.py" /observe.py \
      --ro-bind "$PWD/../pair_views.py" /pair_views.py --ro-bind "$PWD/protocol.json" /rule.json \
      --ro-bind "$PWD/$inputs" /inputs.json --ro-bind "$PWD/$decisions" /carry.json --setenv OPENBLAS_NUM_THREADS 1 \
      /venv/bin/python /observe.py /inputs.json /carry.json /rule.json > "$runtime/result.json"
    cp "$runtime/result.json" "$sample-decisions.json"
done
