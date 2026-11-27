"""Score the saved observer on a distinct motion and evaluate known-scale normalization."""
import sys
import hashlib
import json
from pathlib import Path

import numpy as np
from count_observed_waves import here, count

clip = here.parent/'frozen-bank-01/right-wave-261125714'
trial, = clip.glob('*d675-arm-gravity*thigh1.1*quadratic-lean')
scaled = '--scaled' in sys.argv
padded = '--padded' in sys.argv
detector = padded or '--detector' in sys.argv
scene = 'bank714-padded' if padded else 'bank714-detector' if detector else 'bank714-scaled' if scaled else 'bank714-gray'
inputs = here/'arm-heatmap-transfer'/scene
frozen = json.loads((inputs/'flow-wave-counts.json').read_text())
rig = json.loads((trial/'report.json').read_text())
generation = json.loads((clip/'generation.json').read_text())
scale = rig['body_scale']*rig['arm_ratio']
with np.load(trial/'motion.npz') as motion:
    truth = motion['positions_y_up'][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
    truth[:,:,1]*=-1
result = dict(seed=generation['seed'], trial=trial.name, frames=len(truth), pose_hz=50,
              body_scale=rig['body_scale'],arm_ratio=rig['arm_ratio'], normalized_threshold_m=.08*scale,
              target_sha256=rig['target_sha256'], camera_sha256=hashlib.sha256((here/'composed-half-speed/camera-matrices.json').read_bytes()).hexdigest(),
              physical_reference=count(truth),size_normalized_reference=count(truth/scale),branches={})
for pair in ('original','varied'):
    with np.load(inputs/'background-weights'/f'{pair}-arm-flow.npz') as obs:
        xyz = obs['xyz']
        age = obs['view_age_frames'][:,:,3]
    measured = frozen[scene+'-'+pair]
    assert count(xyz)==measured
    error = np.linalg.norm(xyz[:,3]-truth[:,3],axis=1)*100
    origins = {}
    for label,mask in [('direct',np.all(age==0,axis=0)),('includes_flow',np.any(age>0,axis=0))]:
        e = error[mask & np.isfinite(error)]
        origins[label]=dict(frames=len(e),within_10cm=int(sum(e<=10)),median_cm=float(np.median(e)) if len(e) else None)
    result['branches'][pair]=dict(observed=measured,size_normalized_observed=count(xyz/scale),wrist_error=origins)
if scaled or detector:
    result['zoom'] = json.loads((inputs/'zoom.json').read_text())
out = here.parents[2]/'site/6'/('wave-flow-transfer-padded.json' if padded else 'wave-flow-transfer-detector.json' if detector else 'wave-flow-transfer-scaled.json' if scaled else 'wave-flow-transfer.json')
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
