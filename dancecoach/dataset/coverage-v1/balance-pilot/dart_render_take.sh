#!/bin/bash
# From the project root, preserve original Blender captures on llm-60 and return their checked derivatives.
set -euo pipefail
trial=$(realpath "$1")
out=$2
seed=$3
layout=${4:-8}
[[ $layout == 8 || $layout == sampled-eight ]]
pilot=dancecoach/dataset/coverage-v1/balance-pilot
remote_root=dancecoach-motion/dart-render
if [[ ! -s "$out/motion-check.json" ]]; then
    uv run --offline --with numpy --with scipy --with mujoco python "$pilot/dart_capture.py" "$trial" "$out"
fi
python3 - "$trial" "$out" "$pilot" <<'PY'
from pathlib import Path
import json,sys
trial,folder,pilot=map(Path,sys.argv[1:])
meta=json.loads((folder/'motion-check.json').read_text())
if (pilot/meta['controller_trial']).resolve()!=trial:
    raise ValueError('Output belongs to a different trial')
PY
rsync -aR --exclude='*.mp4' --exclude='training.npz' --exclude='inventory.json' "$out/" "$pilot/dart_capture_index.py" "llm-60:$remote_root/"
ssh llm-60 bash -s -- "$remote_root" "$out" "$seed" "$pilot" "$layout" <<'REMOTE'
set -euo pipefail
cd "$1"
out=$2
python3 - "$out" "$3" "$5" <<'PY'
import json,sys
from pathlib import Path
folder,seed,layout=sys.argv[1:]
path=Path(folder)/'camera-layout.json'
requested={'layout':layout,'seed':int(seed) if layout=='sampled-eight' else None}
if path.exists():
    if json.loads(path.read_text())!=requested: raise ValueError('Camera layout differs on retry')
elif layout=='sampled-eight' and any(Path(folder).glob('*/capture-50hz.json')):
    raise ValueError('Existing capture has no recorded layout')
else:
    path.write_text(json.dumps(requested,indent=2)+'\n')
PY
bash dancecoach/dataset/coverage-v1/render_shard.sh "$out" "$3" "$5"
.venv/bin/python "$4/dart_capture_index.py" "$out"
if [[ ! -s "$out/camera-replay.mp4" ]]; then
    inputs=()
    for cam in Fixed Side LowDolly WideOrbit; do inputs+=(-framerate 50 -i "$out/studio/50hz/$cam/%04d.png"); done
    ffmpeg -loglevel error "${inputs[@]}" -filter_complex 'xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0' -pix_fmt yuv420p -c:v libx264 -crf 19 -movflags +faststart -y "$out/replay.partial.mp4"
    mv "$out/replay.partial.mp4" "$out/camera-replay.mp4"
fi
REMOTE
rsync -a --include='*/' --include='*.json' --include='*.jsonl' --include='joint-view-labels.npz' --include='training.npz' --include='camera-replay.mp4' --exclude='*' "llm-60:$remote_root/$out/" "$out/"
