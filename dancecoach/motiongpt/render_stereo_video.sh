#!/usr/bin/env bash
# Render paired cameras at the recorded sample rate from an exported standing trial.
set -euo pipefail
trial=$(realpath "${1:?provide the standing-controller trial directory}")
output=$(realpath -m "${2:?provide the destination MP4}")
rate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("capture_hz",20))' "$trial/report.json")
frames=$(mktemp -d)
trap 'rm -rf -- "$frames"' EXIT
for camera in front oblique; do
    blender -t 2 -b "$trial/blender-views/$camera.blend" -o "$frames/$camera-####" -F PNG -a > "$frames/$camera.log"
done
ffmpeg -v error -y -framerate "$rate" -i "$frames/front-%04d.png" \
    -framerate "$rate" -i "$frames/oblique-%04d.png" -filter_complex hstack \
    -c:v libx264 -pix_fmt yuv420p -movflags +faststart "$output"
