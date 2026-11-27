#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
mg="$out/../../../motiongpt"
for side in left right; do
    id=261125470
    if [[ $side == right ]]; then id=261125471; fi
    trial="$mg/standing-set/candidates/raise-$side-$id/standing-controller-50hz-d450-world-arms2x"
    dst="$out/training/$side"
    mkdir -p "$dst"
    blender -t 2 -b --python-exit-code 1 -P "$mg/blender_standing_views.py" -- "$trial" --low-side --views-output "$dst" >"$dst/export.log"
    blender -t 2 -b "$dst/low-side.blend" -o "$dst/low-####" -F PNG -a >"$dst/render.log"
done
