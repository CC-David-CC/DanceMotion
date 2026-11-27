"""Test frozen raise appearance models on an actuated two-wave performance."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from guided_front import predict

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'observer/live-pose'),str(root/'observer/single_view'),str(root/'motiongpt')]
from shirt_observer import sha,decode,observe
from benchmark import source_id
from refine_arm_reach import fundamental
from triangulate import reconstruct
from run_standing_suite import wave_crossings

cv2.setNumThreads(2)
trial=root/'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450'
cal=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
cameras={v:{k:cam[k] for k in ('world_to_camera','projection','resolution')} for v,cam in cal['views'].items()}
baseline=json.loads((here/'mixed-shirt-green-results.json').read_text())
source=source_id(trial.parent)
assert source not in baseline['source_hashes'].values()
clip=root/'site/10/wave-420-two-views-50hz.mp4'
raw,oblique=observe(clip,stride=10)
images=decode(clip,'gray','crop=320:320:0:0',320)[::10]
assert len(images)==len(cal['time_s'][::10])
outputs=dict(oblique_candidates=raw,oblique=oblique)
for label,file,key in [('blue','front-raise-templates.npz','control_sha256'),('mixed','mixed-shirt-templates.npz','mixed_sha256')]:
    assert sha(here/file)==baseline[key]
    with np.load(here/file) as model:
        bank=[model[j] for j in ('shoulder','elbow','wrist')]
    _,points=predict(images,oblique,bank,fundamental(cameras))
    valid=np.isfinite(points).all(axis=(1,2))
    xyz=np.full((len(points),3,3),np.nan)
    if valid.any():
        xyz[valid]=reconstruct({'front':points[valid],'oblique':oblique[valid]},cameras)
    outputs[label]=xyz
    outputs[label+'_front']=points
np.savez_compressed(here/'wave-transfer-predictions.npz',**outputs)
with np.load(trial/'motion.npz') as motion:
    truth=motion['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
truth[:,:,1]*=-1

def crossings(xyz):
    arm=xyz[:,2]-xyz[:,0]
    return [frames for _,frames in wave_crossings(arm[:,0],arm[:,2]>0)]

report=dict(video_sha256=sha(clip),source_sha256=source,criterion='8 cm alternating horizontal excursions in room X while wrist above shoulder; gaps split intervals',
            true_crossings_50hz=crossings(truth),true_crossings_5hz=crossings(truth[::10]),frames_5hz=len(images),cases={})
for label in ('blue','mixed'):
    xyz=outputs[label]
    valid=np.isfinite(xyz).all(axis=(1,2))
    oracle=truth[::10].copy()
    oracle[~valid]=np.nan
    err=100*np.linalg.norm(xyz[valid,2]-oracle[valid,2],axis=1)
    true_shoulder=xyz.copy()
    true_shoulder[:,0]=oracle[:,0]
    true_wrist=xyz.copy()
    true_wrist[:,2]=oracle[:,2]
    report['cases'][label]=dict(diagnostic_true_shoulder=crossings(true_shoulder),
        diagnostic_true_wrist=crossings(true_wrist),complete=int(valid.sum()),mean_wrist_cm=float(err.mean()) if len(err) else None,
        p95_wrist_cm=float(np.percentile(err,95)) if len(err) else None,
        true_crossings_with_same_gaps=crossings(oracle),estimated_crossings_5hz=crossings(xyz))
(here/'wave-transfer-results.json').write_text(json.dumps(report,indent=2)+'\n')
