#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
appearance=blender-views
output=recovery-ankle-predictions.json
if [[ ${1:-} == --skinned ]]; then
    appearance=skinned-views
    output=skinned-recovery-ankle-predictions.json
fi
jobdir=$(mktemp -d)
trap 'rm -rf "$jobdir"' EXIT
uv venv --python /usr/bin/python3 "$jobdir/env"
uv pip install --offline --link-mode copy --python "$jobdir/env/bin/python" mediapipe==0.10.32
observer=observe_ankles.py
model=../../../observer/live-pose/pose_landmarker_lite.task
mount=/model.task
observer_args=()
if [[ ${1:-} == --trained || ${1:-} == --tracked ]]; then
    appearance=skinned-views
    output=trained-recovery-ankle-predictions.json
    observer=ankle-baseline/infer.py
    model=ankle-baseline/ankles.npz
    mount=/ankles.npz
    if [[ $1 == --tracked ]]; then
        output=tracked-recovery-ankle-predictions.json
        observer_args=(--track)
    fi
fi
scale=${2:-1}
case "$scale" in
    transfer|prompted|constrained|retry) output="ankle-$scale/$output" ;;
    1) ;;
    0.85|1.15) output="scale-$scale-$output" ;;
    *) echo "Unsupported body scale $scale" >&2; exit 2 ;;
esac
streams=(A B C D)
i=0
for side in left right; do
    for camera in front oblique; do
        destination="$jobdir/frames/${streams[$i]}"
        mkdir -p "$destination"
        if [[ "$scale" == transfer || "$scale" == prompted || "$scale" == constrained || "$scale" == retry ]]; then
            source_dir="ankle-$scale/$side/$camera"
            for path in "$source_dir"/frame-*.png; do
                cp "$path" "$destination/${path##*frame-}"
            done
            i=$((i+1))
            continue
        fi
        for frame in $(seq 1 10 902); do
            printf -v filename '%04d' "$frame"
            cp "balance-$side-$scale-views/$appearance/$camera/frame-$filename.png" "$destination/$filename.png"
        done
        i=$((i+1))
    done
done
bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --ro-bind "$jobdir/env" /env --ro-bind "$jobdir/frames" /frames --ro-bind "$observer" /observe.py \
      --ro-bind "$model" "$mount" --tmpfs /tmp --proc /proc --dev /dev \
      --setenv HOME /tmp --setenv PATH /usr/bin --setenv OMP_NUM_THREADS 1 \
      /env/bin/python /observe.py "${observer_args[@]}" > "$jobdir/predictions.json"
mv "$jobdir/predictions.json" "$output"
