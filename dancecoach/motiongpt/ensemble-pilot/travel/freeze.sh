#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" scipy numpy
for stage in stereo fixed; do
    args=()
    if [ "$stage" = stereo ]; then
      script=../temporal-id/observe.py
      protocol=../temporal-id/protocol.json
    else
      script=../crossing/fixed-view/observe.py
      protocol=../crossing/fixed-view/protocol.json
      args=(--ro-bind "$PWD/stereo.json" /stereo.json)
    fi
    invocation=(/inputs.json /rule.json)
    if [ "$stage" = fixed ]; then invocation=(/inputs.json /stereo.json /rule.json); fi
    bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$runtime/venv" /venv --ro-bind "$PWD/$script" /observe.py \
      --ro-bind "$PWD/../pair_views.py" /pair_views.py --ro-bind "$PWD/$protocol" /rule.json --ro-bind "$PWD/inputs.json" /inputs.json \
      "${args[@]}" --setenv OPENBLAS_NUM_THREADS 1 /venv/bin/python /observe.py "${invocation[@]}" > "$runtime/result.json"
    cp "$runtime/result.json" "$stage.json"
done
