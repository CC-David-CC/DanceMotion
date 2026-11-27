#!/bin/bash
# Run in the Blender capture checkout on llm-60. Camera and motion files stay with their original scenes.
set -euo pipefail
base="$PWD/dancecoach/dataset/coverage-v1"
out=$(realpath "$1")
seed=$2
export PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages"
mapfile -t inputs < <(python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
for row in json.loads((out/"sources.json").read_text()):
    print((out/row["capture_directory"]).resolve())
PY
)
for room in studio rehearsal; do
    if [[ ! -s "$out/$room/scene.json" ]]; then
        blender -b --python-use-system-env -t 4 --python-exit-code 1 -P "$base/compose_group.py" -- \
            --cuda --layout-seed "$seed" "${inputs[@]}" "$out" "$room" >"$out/$room.log" 2>&1
    fi
done
python3 - "$out" "$seed" <<'PY'
import json,sys
from pathlib import Path
for room in ("studio","rehearsal"):
    assert json.loads((Path(sys.argv[1])/room/"scene.json").read_text())["layout_seed"]==int(sys.argv[2])
PY
.venv/bin/python "$base/pack_group.py" "$out" "$out/sources.json"
.venv/bin/python "$base/balance-pilot/dart_group_wrist_views.py" "$out"
readarray -t view < <(.venv/bin/python - "$out" <<'PY'
import json,sys
from pathlib import Path
r=json.loads((Path(sys.argv[1])/"wrist-views.json").read_text())["pairs"][0]
print(r["room"],r["blocked_view"],r["other_view"],sep="\n")
PY
)
ffmpeg -v error -framerate 50 -i "$out/${view[0]}/rgb/${view[1]}/%04d.png" \
    -framerate 50 -i "$out/${view[0]}/rgb/${view[2]}/%04d.png" -filter_complex hstack \
    -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart -y "$out/two-views.mp4"
