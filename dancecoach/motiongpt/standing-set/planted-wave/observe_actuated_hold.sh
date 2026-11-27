#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cal=("$here"/composed-half-speed/*body1.1*/blender-views/calibration-and-joints.json)
bank=${1:-held}
case $bank in
 held) trials="$here/composed-held-first";;
 bank914) trials="$here/../frozen-bank-02/right-wave-261125914"; export WAVE_CAPTURE_ROOT="$here/bank914-camera";;
 *) exit 2;;
esac
for rig in thighs torso; do
 scale=0.9
 if [[ $rig == torso ]]; then scale=1.1; fi
 trial=("$trials"/*body"$scale"*)
 out="${WAVE_CAPTURE_ROOT:-$here/arm-heatmap-transfer}/$bank-$rig"
 mkdir -p "$out"
 uv run --offline --with scipy --with opencv-python-headless python "$here/../../render_bend_skin.py" --trial "$trial" --calibration "$cal" --body-scale "$scale" --stride 1 --plain --output "$out/paired.mp4" --frames-dir "$out"
 uv run --offline --with opencv-python-headless python - "$out" "$trial/motion.npz" <<'PY'
from pathlib import Path
import sys,json,cv2,numpy as np
out=Path(sys.argv[1])
zoom={}
for view in ('front','oblique'):
    files=sorted((out/view).glob('frame-*.png'))
    with np.load(sys.argv[2]) as motion:
        assert len(files)==len(motion["positions_y_up"])
    first=cv2.imread(str(files[0]),cv2.IMREAD_GRAYSCALE)
    y=np.where(abs(first.astype(int)-int(first[0,0]))>12)[0]
    height=int(np.ptp(y))+1
    scale=246/height
    matrix=cv2.getRotationMatrix2D((159.5,159.5),0,scale)
    panels=[]
    for file in files:
        image=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
        crop=cv2.warpAffine(image,matrix,(320,320),borderValue=int(image[0,0]))
        panels.append(cv2.resize(crop,(160,160),interpolation=cv2.INTER_AREA))
    np.savez_compressed(out/f'rgb-wave-{view}.npz',images=np.stack(panels))
    zoom[view]=dict(scale=scale,center_px=159.5,initial_height_px=height,target_height_px=246)
(out/'zoom.json').write_text(json.dumps(zoom,indent=2)+'\n')
PY
 bash "$here/compare_background_weights.sh" "$bank-$rig"
 uv run --offline --with scipy --with opencv-python-headless python "$here/flow_wave_counter.py" --scene "$bank-$rig"
done
