#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
uv run --offline --with opencv-python-headless --with scipy python mixed/mirrored/size_inputs.py
for branch in mixed mixed/mirrored; do
    target="dancecoach-vision/sizes-731-${branch##*/}"
    ssh llm-60 "mkdir -p $target"
    rsync -a "$branch/arm-heatmaps.pt" model.py run.py input-{441small,451small,451large,left911small}-*.npz "llm-60:$target/"
    ssh llm-60 "cd $target && ~/DanceMotion-Kimodo-Pilot/.venv/bin/python run.py --inference-only"
    rsync -a "llm-60:$target/pred-*.npz" "$branch/"
done
python3 mixed/agreement/combine.py --first mixed/mirrored --second mixed --out mixed/mirrored/agreement
for branch in mixed mixed/mirrored mixed/mirrored/agreement; do
    uv run --offline --with scipy python qualify.py --results-dir "$branch"
    python3 evaluate.py --results-dir "$branch"
done
