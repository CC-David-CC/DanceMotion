#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
models="$here/../../../evidence/page10/gap-wrist/angle/orbit/wrist-heatmap"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
cp "$models/mixed/arm-heatmaps.pt" "$stage/original.pt"
cp "$models/mixed/mirrored/arm-heatmaps.pt" "$stage/original_mirror.pt"
cp "$models/background/mixed/arm-heatmaps.pt" "$stage/varied.pt"
cp "$models/background/mirrored/arm-heatmaps.pt" "$stage/varied_mirror.pt"
if (( $# == 0 )); then set -- mesh-black mesh-gray; fi
for appearance in "$@"; do
 out="${WAVE_CAPTURE_ROOT:-$here/arm-heatmap-transfer}/$appearance"
 remote="dancecoach-vision/planted-wave-bgweights-$appearance"
 rsync -rt "$here/infer_arm_heatmaps.py" "$models/model.py" "$stage"/*.pt "$out"/rgb-*.npz "llm-60:$remote/"
 ssh llm-60 "cd $remote && ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer_arm_heatmaps.py original original_mirror varied varied_mirror"
 mkdir -p "$out/background-weights"
 rsync -rt "llm-60:$remote/pred-*.npz" "$out/background-weights/"
done
