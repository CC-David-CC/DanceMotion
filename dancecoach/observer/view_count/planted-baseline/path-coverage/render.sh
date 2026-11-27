#!/bin/bash
# Run from the DanceMotion checkout on the render host.
set -eu
source_dir="$PWD/dancecoach/dataset/planted-capture/$1"
out="$PWD/dancecoach/dataset/planted-capture/paths-$2-$1"
mkdir -p "$out"
export DANCECOACH_CUDA=1 PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages"
for file in geometry.npz motion.npz generation.json motion-check.json rig-report.json; do
    cp "$source_dir/$file" "$out/$file"
done
for room in studio rehearsal; do
    if [ ! -s "$out/$room/capture-50hz.json" ]; then
        blender -b --python-use-system-env -t 6 --python-exit-code 1 -P dancecoach/dataset/render_prompt_studio.py -- --training-orbits --path-seed "$2" "$out" "$room" > "$out/$room.log" 2>&1
    fi
done
blender -b --python-use-system-env -t 6 --python-exit-code 1 -P dancecoach/dataset/check_prompt_studio.py -- --training-orbits "$out" > "$out/check.log" 2>&1
.venv/bin/python dancecoach/observer/view_count/pack.py "$out" "$out/training.npz"
