#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
captures=../../dataset/prompt-studio
out=orbit-heatmap
remote=dancecoach-motion/view-count
mkdir -p "$out"
uv run --offline --with numpy python merge_camera_packs.py train.npz "$captures/raise-right-fit/training-orbits/packed.npz" "$out/train-right.npz"
uv run --offline --with numpy python merge_camera_packs.py "$captures/left-train-203/packed.npz" "$captures/left-train-203/training-orbits/packed.npz" "$out/train-left.npz"
ssh llm-60 "mkdir -p $remote/$out"
rsync -a "$out"/train-*.npz heatmap.py "llm-60:$remote/$out/"
ssh llm-60 "cd $remote/$out && ../../legacy/bin/python heatmap.py train model.pt train-right.npz train-left.npz --mirror && ../../legacy/bin/python heatmap.py infer model.pt ../both-raises/eight/rgb.npz left-pixels.npy && ../../legacy/bin/python heatmap.py infer model.pt ../held-out-rgb.npz right-pixels.npy"
rsync -a "llm-60:$remote/$out/model.pt" "llm-60:$remote/$out/left-pixels.npy" "llm-60:$remote/$out/right-pixels.npy" "$out/"
uv run --offline --with numpy python score_heatmap.py "$out"
ln -sf left-camera.npy "$out/predicted-camera-4.npy"
uv run --offline --with numpy python check_path_agreement.py "$captures/left-test-461/eight" "$out"
uv run --offline --with numpy --with pillow python replay_camera_paths.py "$captures/left-test-461/eight" "$out/left-camera.npy" "$out/wrist.mp4"
