"""Score full-frame and centered crops of the two-view simulated webcam fixture."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'observer/live-pose'))
sys.path.insert(0, str(root / 'observer/single_view'))
from triangulate import reconstruct
from serve import MODEL, arm_candidates, mp, vision


def rise(joints):
    return (joints[:, 0, 1] - joints[:, 2, 1]) / np.linalg.norm(np.diff(joints, axis=1), axis=2).sum(axis=1)


def score(points, target):
    valid = np.isfinite(points).all(axis=(1, 2))
    predicted = rise(points)
    truth = rise(target)
    peak = int(np.nanargmax(predicted)) if valid.any() else None
    return dict(measured=int(valid.sum()), total=len(valid),
                measurable_above_shoulder=int((valid & (truth > 0)).sum()), total_above_shoulder=int((truth > 0).sum()),
                mean_wrist_error_px=float(np.linalg.norm(points[valid, 2]-target[valid, 2], axis=1).mean()) if valid.any() else None,
                peak_frame=peak, predicted_peak=float(predicted[peak]) if valid.any() else None,
                true_peak=float(truth.max()), truth_at_selected_peak=float(truth[peak]) if valid.any() else None)


options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), num_poses=2)
report = dict(model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(), fps=5, trials={})
arrays = {}
with vision.PoseLandmarker.create_from_options(options) as estimator:
    for size, video in [('0.9', root/'site/10/raise-right-two-views.mp4'), ('1.1', here/'raise-right-larger-two-views.mp4'),
                        ('seed471', here/'raise-right-471-two-views.mp4')]:
        standing=root/'motiongpt/standing-set'
        pattern=('candidates/raise-right-261125471/*' if size=='seed471' else f'raise-right/*body{size}*-scaled-gains')
        path, = standing.glob(pattern+'/blender-views/calibration-and-joints.json')
        calibration = json.loads(path.read_text())
        raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-f','rawvideo','-pix_fmt','rgb24','-'])
        frames = np.frombuffer(raw, np.uint8).reshape(-1,640,320,3)
        trial = dict(calibration=str(path.relative_to(root)),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), views={})
        report['trials'][size]=trial
        for i, name in enumerate(('front','oblique')):
            target = np.array(calibration['views'][name]['pixels'])[::10,[17,19,21]]
            assert len(frames)==len(target)
            results = {}
            for margin in (0,16,32):
                points = np.full(target.shape,np.nan)
                for t, image in enumerate(frames[:,320*i:320*(i+1)]):
                    poses = arm_candidates(estimator,image[margin:320-margin,margin:320-margin],margin,margin,(320,320))
                    if len(poses)==1:
                        for j,joint in enumerate(('right_shoulder','right_elbow','right_wrist')):
                            if joint in poses[0]:
                                points[t,j]=np.array(poses[0][joint])*320
                arrays[f'{size}_{name}_margin_{margin}']=points
                results[str(margin)]=score(points,target)
                if margin==0:
                    full=points
                else:
                    fallback=np.where(np.isfinite(full).all(axis=(1,2))[:,None,None],full,points)
                    results[f'full_then_{margin}']=score(fallback,target)
            trial['views'][name]=results
            arrays[f'{size}_{name}_truth']=target
        with np.load(path.parents[1]/'motion.npz') as motion:
            true_world=motion['positions_y_up'][::10,[17,19,21]][:,:,[0,2,1]].copy()
        true_world[:,:,1]*=-1
        scale=np.linalg.norm(np.diff(true_world,axis=1),axis=2).sum(axis=1)
        true_rise=(true_world[:,2,2]-true_world[:,0,2])/scale
        trial['stereo']={}
        for margin in (0,16,32):
            pixels={}
            for view in ('front','oblique'):
                base=arrays[f'{size}_{view}_margin_0']
                pixels[view]=np.where(np.isfinite(base).all(axis=(1,2))[:,None,None],base,
                                      arrays[f'{size}_{view}_margin_{margin}'])
            both=np.isfinite(pixels['front']).all(axis=(1,2)) & np.isfinite(pixels['oblique']).all(axis=(1,2))
            if not both.any():
                trial['stereo'][str(margin)]=dict(measured=0,frames=len(both))
                continue
            xyz=reconstruct({v:p[both] for v,p in pixels.items()},calibration['views'])
            lengths=np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(axis=1)
            estimate=(xyz[:,2,2]-xyz[:,0,2])/lengths
            err=np.linalg.norm(xyz[:,2]-true_world[both,2],axis=1)
            trial['stereo'][str(margin)]=dict(measured=int(both.sum()),frames=len(both),
                wrist_mean_error_cm=float(100*err.mean()),wrist_p95_error_cm=float(100*np.percentile(err,95)),
                estimated_peak=float(estimate.max()),true_peak=float(true_rise.max()),
                truth_at_selected_peak=float(true_rise[both][estimate.argmax()]))
            residuals=[]
            for view,cam in calibration['views'].items():
                projection=np.asarray(cam['projection'])@cam['world_to_camera']
                clip=xyz@projection[:,:3].T+projection[:,3]
                uv=(1+clip[:,:,:2]/clip[:,:,3:]*[1,-1])*np.asarray(cam['resolution'])/2
                residuals.append(np.linalg.norm(uv-pixels[view][both],axis=2))
            accepted=np.max(residuals,axis=(0,2))<=5
            trial['stereo'][str(margin)]['reprojection_within_5px']=dict(measured=int(accepted.sum()),
                wrist_mean_error_cm=float(100*err[accepted].mean()) if accepted.any() else None,
                wrist_max_error_cm=float(100*err[accepted].max()) if accepted.any() else None,
                estimated_peak=float(estimate[accepted].max()) if accepted.any() else None)
            pairs=np.full_like(true_world,np.nan)
            pairs[both]=xyz
            arrays[f'{size}_stereo_fallback_{margin}_world_m']=pairs
np.savez_compressed(here/'raise-crop-landmarks.npz',**arrays)
(here/'raise-crop-results.json').write_text(json.dumps(report,indent=2)+'\n')
