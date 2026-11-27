"""Compare two ways of choosing arm crops using only calibrated image residuals."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root/'observer/single_view'))
from triangulate import reconstruct


def recover(views, cameras):
    n = len(views['front'][0])
    combinations = list(product((0,16,32),repeat=2))
    xyz = np.full((len(combinations),n,3,3),np.nan)
    residual = np.full((len(combinations),n,3),np.inf)
    for k, margins in enumerate(combinations):
        px = {name:views[name][margin] for name,margin in zip(('front','oblique'),margins)}
        valid = np.isfinite(px['front']).all(axis=-1) & np.isfinite(px['oblique']).all(axis=-1)
        if not valid.any():
            continue
        pts = reconstruct({name:p[valid] for name,p in px.items()}, cameras)
        errors = []
        for name,camera in cameras.items():
            matrix = np.asarray(camera['projection'])@camera['world_to_camera']
            clip = pts@matrix[:,:3].T + matrix[:,3]
            pixels = (1+clip[:,:2]/clip[:,3:]*[1,-1])*np.asarray(camera['resolution'])/2
            errors.append(np.where(clip[:,3]>0,np.linalg.norm(pixels-px[name][valid],axis=1),np.inf))
        residual[k,valid] = np.max(errors,axis=0)
        xyz[k,valid] = pts
    frames,joints = np.indices((n,3))
    whole = residual.max(axis=2).argmin(axis=0)
    separate = residual.argmin(axis=0)
    outputs = {}
    for mode,winner in [('whole_arm',whole[:,None]),('per_joint',separate)]:
        pose = xyz[winner,frames,joints].copy()
        pose[residual[winner,frames,joints]>5] = np.nan
        outputs[mode] = pose
    return outputs


def score(pose, truth, valid):
    selected = pose[valid]
    row = dict(measured=int(valid.sum()),total=len(valid))
    if not len(selected):
        return row
    error = np.linalg.norm(selected[:,2]-truth[valid,2],axis=1)*100
    def height(joints):
        return (joints[:,2,2]-joints[:,0,2])/np.linalg.norm(np.diff(joints,axis=1),axis=2).sum(axis=1)
    return dict(**row,wrist_mean_cm=float(error.mean()),wrist_max_cm=float(error.max()),
                peak_arm_lengths=float(height(selected).max()),true_clip_peak=float(height(truth).max()))


report = {}
predictions = {}
configs=json.loads((here/'raise-crop-results.json').read_text())['trials']
with np.load(here/'raise-crop-landmarks.npz') as saved:
    for trial,config in configs.items():
        path=root/config['calibration']
        cams=json.loads(path.read_text())['views']
        views={v:{m:saved[f'{trial}_{v}_margin_{m}'] for m in (0,16,32)} for v in cams}
        poses=recover(views,cams)
        for name,pose in poses.items():
            predictions[f'{trial}_{name}']=pose
        with np.load(path.parents[1]/'motion.npz') as motion:
            truth=motion['positions_y_up'][::10,[17,19,21]][:,:,[0,2,1]].copy()
        truth[:,:,1]*=-1
        valid={name:np.isfinite(pose).all(axis=(1,2)) for name,pose in poses.items()}
        common=np.logical_and.reduce(list(valid.values()))
        report[trial]={name:dict(all=score(pose,truth,valid[name]),common=score(pose,truth,common))
                       for name,pose in poses.items()}
        height=(truth[:,2,2]-truth[:,0,2])/np.linalg.norm(np.diff(truth,axis=1),axis=2).sum(axis=1)
        peak=int(height.argmax())
        diagnosis=dict(source_frame_zero_based=10*peak,views={})
        for view,crops in views.items():
            target=saved[f'{trial}_{view}_truth'][peak,2]
            candidates=[points[peak,2] for points in crops.values() if np.isfinite(points[peak,2]).all()]
            errors=[float(np.linalg.norm(pt-target)) for pt in candidates]
            row=dict(wrist_candidates=len(errors),best_possible_wrist_error_px=min(errors) if errors else None)
            if errors:
                best=candidates[int(np.argmin(errors))]
                left=np.asarray(cams[view]['pixels'])[10*peak,20]
                row['same_candidate_distance_to_left_wrist_px']=float(np.linalg.norm(best-left))
            diagnosis['views'][view]=row
        report[trial]['true_sampled_peak_diagnostic']=diagnosis
np.savez_compressed(here/'selected-raise-crops.npz',**predictions)
(here/'selected-raise-crops.json').write_text(json.dumps(report,indent=2)+'\n')
