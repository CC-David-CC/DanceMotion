#!/usr/bin/env bash
# Run locally with a verified studio capture on llm-49. Mount anonymous images and calibration separately.
set -euo pipefail
capture=$1
verified=$2
out=$3
envdir=$(realpath "$4")
freeze=$5
repo=$(pwd)
lab=dancecoach/dataset/coverage-v1/balance-pilot
observer=dancecoach/motiongpt/standing-set/one-leg-balance/observe_ankles.py
model=dancecoach/observer/live-pose/pose_landmarker_lite.task
mkdir -p "$out"
job=$(mktemp -d)
trap 'rm -rf "$job"' EXIT
for name in studio-verification.json observer-calibration.json; do
    rsync -a "llm-49:Projects/DanceMotion/$verified/$name" "$job/"
done
python3 - "$job" "$freeze" "$lab/count_rgb_rises.py" <<'PY'
import hashlib,json,sys
from pathlib import Path
job,freeze,counter=map(Path,sys.argv[1:])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(counter)==json.loads(freeze.read_text())['counter_sha256']
assert digest(job/'observer-calibration.json')==json.loads((job/'studio-verification.json').read_text())['observer_calibration_sha256']
PY
rsync -a "llm-49:Projects/DanceMotion/$capture/studio/capture-50hz.json" "$job/"
for spec in A:Fixed B:LowDolly C:Side; do
    stream=${spec%:*}
    cam=${spec#*:}
    mkdir -p "$job/frames/$stream"
    rsync -a --include='???0.png' --exclude='*' "llm-49:Projects/DanceMotion/$capture/studio/50hz/$cam/" "$job/frames/$stream/"
done
python3 - "$job" <<'PY'
import hashlib,json,sys
from pathlib import Path
job=Path(sys.argv[1])
receipt=json.loads((job/'studio-verification.json').read_text())
manifest=(job/'capture-50hz.json').read_bytes()
assert hashlib.sha256(manifest).hexdigest()==receipt['manifest_sha256']
hashes={(row['camera'],row['tick']):row['sha256'] for row in json.loads(manifest)}
for stream,camera in {'A':'Fixed','B':'LowDolly','C':'Side'}.items():
    frames=sorted((job/'frames'/stream).glob('*.png'))
    assert [int(p.stem) for p in frames]==list(range(0,receipt['frames_per_view'],10))
    for path in frames:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[camera,int(path.stem)]:
            raise ValueError(f'Capture hash mismatch for {camera}/{path.name}')
PY
sandbox=(bwrap --unshare-all --die-with-parent --clearenv --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind "$envdir" /env --tmpfs /tmp --proc /proc --dev /dev --setenv HOME /tmp --setenv PATH /usr/bin)
"${sandbox[@]}" --ro-bind "$job/frames" /frames --ro-bind "$repo/$observer" /observe.py --ro-bind "$repo/$model" /model.task /env/bin/python /observe.py > "$job/predictions.json"
mkdir "$job/result"
"${sandbox[@]}" --ro-bind "$job/predictions.json" /predictions.json --ro-bind "$job/observer-calibration.json" /calibration.json --ro-bind "$repo/$lab/count_rgb_rises.py" /count.py --bind "$job/result" /result /env/bin/python /count.py /predictions.json /calibration.json /result/count.json
# IMAGE-mode detections are independent per frame. Reuse only the fixed and low-dolly streams.
python3 - "$job" <<'PAIR'
import json,sys
from pathlib import Path
job=Path(sys.argv[1])
pred=json.loads((job/'predictions.json').read_text())
pred['records']=[row for row in pred['records'] if row['stream'] in ('A','B')]
cal=json.loads((job/'observer-calibration.json').read_text())
(job/'pair-calibration.json').write_text(json.dumps({key:cal[key] for key in ('A','B')}))
(job/'pair-predictions.json').write_text(json.dumps(pred))
PAIR
"${sandbox[@]}" --ro-bind "$job/pair-predictions.json" /predictions.json --ro-bind "$job/pair-calibration.json" /calibration.json --ro-bind "$repo/$lab/count_rgb_rises.py" /count.py --bind "$job/result" /result /env/bin/python /count.py /predictions.json /calibration.json /result/fixed-lowdolly-count.json
cp "$job/result/fixed-lowdolly-count.json" "$out/"
cp "$job/predictions.json" "$job/studio-verification.json" "$job/result/count.json" "$out/"
