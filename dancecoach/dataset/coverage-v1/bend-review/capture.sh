#!/usr/bin/env bash
# Run from the native Blender capture checkout on llm-60.
set -eu
base="$PWD/dancecoach/dataset/coverage-v1"
export PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages"
first="$base/shards/knee-bend-261133034-small"
second="$base/shards/knee-bend-261130011-large"
capture() {
    local out="$base/supplement-groups/$1" room
    mkdir -p "$out"
    for room in studio rehearsal; do
        if [[ ! -s "$out/$room/scene.json" ]]; then
            blender -b --python-use-system-env -t 3 --python-exit-code 1 -P "$base/compose_group.py" -- \
                --cuda --layout-seed 817 --ticks 570 --first-start-tick "$2" --second-start-tick "$3" \
                "$first" "$second" "$out" "$room" > "$out/$room.log" 2>&1 || return 1
        fi
    done
    .venv/bin/python "$base/pack_group.py" "$out" "$base/lower-body.json" "$base/knee-dip-capture.json"
}
pids=()
capture timing-amber 65 5 & pids+=("$!")
capture timing-fern 35 35 & pids+=("$!")
capture timing-lake 5 65 & pids+=("$!")
result=0
for pid in "${pids[@]}"; do wait "$pid" || result=1; done
exit "$result"
