"""Evaluate a shirt recolor, including which camera contributes to the difference."""
import json
from pathlib import Path
import sys

import numpy as np
import cv2

from guided_front import predict

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'observer/live-pose'),str(root/'observer/single_view')]
from serve import MODEL
from triangulate import reconstruct
from refine_arm_reach import fundamental

from shirt_observer import sha, decode, observe

cv2.setNumThreads(2)
config=json.loads((here/'raise-crop-results.json').read_text())['trials']['seed471']
path=root/config['calibration']
calibration=json.loads(path.read_text())['views']
cams={v:{k:c[k] for k in ('projection','world_to_camera','resolution')} for v,c in calibration.items()}
matrix=fundamental(cams)
baseline=json.loads((here/'guided-raise-results.json').read_text())
weights=here/'front-raise-templates.npz'
assert sha(weights)==baseline['weights_sha256'] and sha(MODEL)==baseline['observer_sha256']
with np.load(weights) as model:
    templates=[model[key] for key in ('shoulder','elbow','wrist')]
videos={'blue':here/'raise-right-471-two-views.mp4','red':here/'raise-right-471-red.mp4'}
assert sha(videos['blue'])==config['video_sha256']
with np.load(here/'guided-raise-predictions.npz') as saved:
    observations={'blue':saved['oblique']}
    original=saved['front_guided']
raw,observations['red']=observe(videos['red'])
outputs={}
for front,path_video in videos.items():
    frames=decode(path_video,'gray','crop=320:320:0:0',320)
    for side,obs in observations.items():
        key=f'{front}_front_{side}_oblique'
        _,points=predict(frames,obs,templates,matrix)
        if front==side=='blue':
            np.testing.assert_equal(points,original)
        valid=np.isfinite(points).all(axis=(1,2))
        xyz=np.full((len(frames),3,3),np.nan)
        xyz[valid]=reconstruct({'front':points[valid],'oblique':obs[valid]},cams)
        outputs[key]=xyz
np.savez_compressed(here/'shirt-transfer-predictions.npz',**outputs,red_oblique_crops=raw)
with np.load(path.parents[1]/'motion.npz') as data:
    truth=data['positions_y_up'][::10,[17,19,21]][:,:,[0,2,1]].copy()
truth[:,:,1]*=-1
def rise(x):
    return (x[:,2,2]-x[:,0,2])/np.linalg.norm(np.diff(x,axis=1),axis=2).sum(axis=1)
valid={key:np.isfinite(x).all(axis=(1,2)) for key,x in outputs.items()}
common=np.logical_and.reduce(list(valid.values()))
report=dict(video_sha256={k:sha(v) for k,v in videos.items()},weights_sha256=sha(weights),
            pose_model_sha256=sha(MODEL),frames=len(truth),common_frames=int(common.sum()),
            true_sampled_peak=float(rise(truth).max()),cases={})
for key,xyz in outputs.items():
    mask=valid[key]
    errors=100*np.linalg.norm(xyz[:,2]-truth[:,2],axis=1)
    report['cases'][key]=dict(measured=int(mask.sum()),common_mean_wrist_cm=float(errors[common].mean()),
        common_p95_wrist_cm=float(np.percentile(errors[common],95)),estimated_peak=float(rise(xyz[mask]).max()))
(here/'shirt-transfer.json').write_text(json.dumps(report,indent=2)+'\n')
