#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime=$(mktemp -d)
trap 'rm -rf "$runtime"' EXIT
uv venv --python /usr/bin/python3 "$runtime/venv"
uv pip install --offline --link-mode copy --python "$runtime/venv/bin/python" numpy scipy
root=../../..
for case in travel orbit; do
    if [ "$case" = travel ]; then
        inputs="$root/travel/inputs.json"; tracks="$root/travel/fixed.json"
    else
        inputs="$root/crossing/dense-inputs.json"; tracks="$root/crossing/fixed-view/dense-decisions.json"
    fi
    python3 - "$tracks" > "$runtime/anchors" <<'PY'
import json,sys
anchors={}
for r in sorted(json.load(open(sys.argv[1])),key=lambda r:r['tick']):
    if r['state']=='stereo':
        anchors.setdefault(r['track'],{k:r[k] for k in ('tick','front','orbit','track')})
print(json.dumps(list(anchors.values())))
PY
    bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --proc /proc --dev /dev --tmpfs /tmp --ro-bind "$runtime/venv" /venv --dir /inputs \
      --ro-bind "$inputs" /inputs/views --ro-bind "$runtime/anchors" /inputs/anchors --ro-bind ../protocol.json /single-rule.json \
      --ro-bind ../observe.py /observe.py --ro-bind "$root/pair_views.py" /pair_views.py --ro-bind observe_pair.py /observe_pair.py \
      --setenv OPENBLAS_NUM_THREADS 1 /venv/bin/python /observe_pair.py > "$runtime/result.json"
    cp "$runtime/result.json" "$case-predictions.json"
done
