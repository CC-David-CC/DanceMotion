#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")" && pwd)
remote=dancecoach-vision/planted-wave-moving-mesh
ssh llm-60 "mkdir -p $remote"
rsync -a "$out/rgb" "$out/../detected/detect.py" "llm-60:$remote/"
ssh llm-60 'cd dancecoach-vision/planted-wave-moving-mesh && export PYTHONPATH="$HOME/dancecoach-vision/deps" && py="$HOME/DanceMotion-Kimodo-Pilot/.venv/bin/python" && "$py" detect.py --expected-count 914 && "$py" ../planted-wave-moving-markers/infer.py ../point-tracking/detector/torso/box/vitpose/model'
for file in native.json boxes.json predictions.json; do scp -q "llm-60:$remote/$file" "$out/"; done
