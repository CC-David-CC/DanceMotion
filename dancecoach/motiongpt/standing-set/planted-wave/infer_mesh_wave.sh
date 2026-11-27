#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
bundle="$here/../../../evidence/page10/gap-wrist/angle/orbit/wrist-heatmap/mixed/agreement/bundle"
for appearance in mesh-black mesh-gray; do
 out="$here/arm-heatmap-transfer/$appearance"
 uv run --offline --with opencv-python-headless python - "$out" <<'PY'
from pathlib import Path
import sys
import cv2
import numpy as np
folder = Path(sys.argv[1])
for view in ('front','oblique'):
    frames = sorted((folder/view).glob('frame-*.png'))
    assert len(frames)==457
    images = [cv2.resize(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE),(160,160),interpolation=cv2.INTER_AREA) for path in frames]
    np.savez_compressed(folder/f'rgb-wave-{view}.npz',images=np.stack(images))
PY
 remote="dancecoach-vision/planted-wave-$appearance"
 rsync -rt "$here/infer_arm_heatmaps.py" "$bundle"/{waves.pt,mixed.pt,model.py} "$out"/rgb-*.npz "llm-60:$remote/"
 ssh llm-60 "cd $remote && ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer_arm_heatmaps.py"
 rsync -rt "llm-60:$remote/pred-*.npz" "$out/"
 uv run --offline --with scipy python "$here/score_arm_heatmaps.py" "$appearance"
done
