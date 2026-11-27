#!/bin/bash
set -eu
# From the capture checkout, render a prepared trial in both rooms.
out=$(realpath "$1")
seed=$2
rig=(--mixed-rig --path-seed "$seed")
if [[ ${3:-4} == 8 ]]; then rig=(--eight); fi
if [[ ${3:-4} == sampled-eight ]]; then rig=(--eight --sampled-eight --path-seed "$seed"); fi
export DANCECOACH_CUDA=1 PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages"
bl=(blender -b --python-use-system-env -t 4 --python-exit-code 1 -P)
for room in studio rehearsal; do
    if [ ! -s "$out/$room/capture-50hz.json" ]; then
        "${bl[@]}" dancecoach/dataset/render_prompt_studio.py -- "${rig[@]}" "$out" "$room" > "$out/$room.log" 2>&1
    fi
done
"${bl[@]}" dancecoach/dataset/check_prompt_studio.py -- "${rig[@]}" "$out" > "$out/check.log" 2>&1
"${bl[@]}" dancecoach/dataset/coverage-v1/label_views.py -- "$out" > "$out/view-label.log" 2>&1
.venv/bin/python dancecoach/observer/view_count/pack.py "$out" "$out/training.npz"
