#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
capture=../../dataset/prompt-studio/left-test-461/eight
out=both-raises/eight
mkdir -p "$out"
uv run --offline --with numpy python - "$capture/packed.npz" "$out/rgb.npz" <<'PY'
import numpy as np,sys
with np.load(sys.argv[1]) as f:
    rgb=f["rgb"]
    assert rgb.shape[2] == 8
    np.savez_compressed(sys.argv[2],rgb=rgb,group=f["group"],layout=rgb.shape[:3])
PY
remote=dancecoach-motion/view-count/both-raises
ssh llm-60 "mkdir -p $remote/eight"
rsync -a "$out/rgb.npz" both-raises/mixed/model-4.pt "llm-60:$remote/eight/"
ssh llm-60 "cd $remote && ../../legacy/bin/python fit.py predict eight/rgb.npz eight --predict-views 4"
rsync -a "llm-60:$remote/eight/predicted-camera-4.npy" "$out/"
uv run --offline --with numpy python score_raises.py "$capture/packed.npz" "$out/predicted-camera-4.npy" left "$out/scores.json"
uv run --offline --with numpy --with pillow python replay_camera_paths.py "$capture" "$out/predicted-camera-4.npy" "$out/wrist.mp4"
