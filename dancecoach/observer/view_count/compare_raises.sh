#!/usr/bin/env bash
# Existing right-only checkpoint and both independent left captures must be present.
set -euo pipefail
cd "$(dirname "$0")"
train=../../dataset/prompt-studio/left-train-203/packed.npz
test=../../dataset/prompt-studio/left-test-461/packed.npz
out=both-raises
mkdir -p "$out"/{baseline,mixed}
uv run --offline --with numpy python - "$train" "$test" "$out" <<'PY'
import numpy as np,sys
from pathlib import Path
train,test,out=map(Path,sys.argv[1:])
groups=[]
for p in (train,test,Path("train.npz"),Path("held-out.npz")):
    with np.load(p) as f:
        groups.append(str(f["group"]))
assert len(set(groups))==4
with np.load(test) as f:
    rgb=f["rgb"]
    np.savez_compressed(out/"left-rgb.npz",rgb=rgb, group=f["group"], layout=rgb.shape[:3])
PY
remote=dancecoach-motion/view-count/both-raises
ssh llm-60 "mkdir -p $remote/{baseline,mixed}"
rsync -a fit.py "$out/left-rgb.npz" llm-60:"$remote/"
rsync -a paired/weights/model-4.pt llm-60:"$remote/baseline/"
ssh llm-60 "cd $remote && ../../legacy/bin/python fit.py predict left-rgb.npz baseline --predict-views 4"
rsync -a llm-60:"$remote/baseline/predicted-camera-4.npy" "$out/baseline/left.npy"
uv run --offline --with numpy python score_raises.py "$test" "$out/baseline/left.npy" left "$out/baseline/left.json"
rsync -a "$train" llm-60:"$remote/left-train.npz"
ssh llm-60 "cd $remote && ../../legacy/bin/python fit.py fit-paired ../train.npz mixed --extra-training-take left-train.npz"
for side in left right; do
    rgb=left-rgb.npz
    archive=$test
    if [[ $side == right ]]; then rgb=../held-out-rgb.npz; archive=held-out.npz; fi
    ssh llm-60 "cd $remote && ../../legacy/bin/python fit.py predict $rgb mixed --predict-views 4 && mv mixed/predicted-camera-4.npy mixed/$side.npy"
    rsync -a "llm-60:$remote/mixed/$side.npy" "$out/mixed/"
    uv run --offline --with numpy python score_raises.py "$archive" "$out/mixed/$side.npy" "$side" "$out/mixed/$side.json"
done
rsync -a "llm-60:$remote/mixed/model-4.pt" "$out/mixed/"
uv run --offline --with numpy python score_raises.py held-out.npz paired/weights/predicted-camera-4.npy right "$out/baseline/right.json"
