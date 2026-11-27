#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")" && pwd)
remote=dancecoach-vision/planted-wave-moving-markers-detected
ssh llm-60 'bash -s' <<'REMOTE'
set -eu
cd ~/dancecoach-vision
mkdir -p planted-wave-moving-markers-detected/rgb/wave/{front,moving}
cd planted-wave-moving-markers-detected
for ((i=0;i<457;i++)); do
    printf -v tick '%04d' "$i"
    printf -v frame '%04d' "$((i+1))"
    ln -sf "../../../../planted-wave-half-stereo/rgb/front-rgb-$frame.png" "rgb/wave/front/$tick.png"
    ln -sf "../../../../planted-wave-moving-markers/rgb/moving-$tick.png" "rgb/wave/moving/$tick.png"
done
cp ../held-out-wave-482-person-boxes/detect.py .
cp ../planted-wave-moving-markers/infer.py .
export PYTHONPATH="$HOME/dancecoach-vision/deps"
py="$HOME/DanceMotion-Kimodo-Pilot/.venv/bin/python"
"$py" detect.py --expected-count 914
"$py" infer.py ../point-tracking/detector/torso/box/vitpose/model
REMOTE
for file in native.json boxes.json predictions.json detect.py; do
    scp -q "llm-60:$remote/$file" "$out/"
done
