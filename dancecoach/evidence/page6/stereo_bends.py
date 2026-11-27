"""Recover bend depth on paired RGB detections and score the same frames in all views."""
import json
from pathlib import Path
import sys

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root/'observer/single_view'))
from triangulate import reconstruct

site = root/'site/6'
suite = root/'motiongpt/standing-set'
camera_path = next((suite/'raise-right').glob('*body0.9*/blender-views/calibration-and-joints.json'))
camera_keys = ('projection','world_to_camera','resolution')
cams = {v:{k:c[k] for k in camera_keys} for v,c in json.loads(camera_path.read_text())['views'].items()}

def normalized_depth(positions, vertical, baseline, direction):
    hip = positions[:,0,:,vertical].mean(1)
    length = np.linalg.norm(positions[baseline,0]-positions[baseline,1],axis=-1).mean()
    return direction*(hip-hip[baseline].mean())/length

def worst_reprojection_error(recovered, pixels, cameras):
    """Maximum back-projection discrepancy over both cameras and all four joints."""
    errors = []
    for view, camera in cameras.items():
        matrix = np.array(camera['projection']) @ np.array(camera['world_to_camera'])
        clip = recovered @ matrix[:, :3].T + matrix[:, 3]
        xy = clip[..., :2] / clip[..., 3, None]
        predicted = (1 + xy * [1, -1]) * np.array(camera['resolution']) / 2
        error = np.linalg.norm(predicted - pixels[view], axis=-1)
        errors.append(np.where(clip[..., 3] > 0, error, np.inf))
    return np.max(errors, axis=(0, 2, 3))


scores = []
screened = []
for stem in ('bend-human','bend-human-plain'):
    observations = json.loads((folder/f'{stem}-observations.json').read_text())
    for ref in json.loads((site/'bend-depths.json').read_text()):
        rows = [r for r in observations['samples'] if r['build']==ref['segment']]
        by_view = {v:{r['frame']:r['pose'] for r in rows if r['view']==v and r['pose'] is not None} for v in cams}
        paired = sorted(by_view['front'].keys() & by_view['oblique'].keys())
        frames = np.array(paired, dtype=int)
        times = frames/5
        baseline = (.5 <= times+.02) & (times+.02 <= 1.)
        row = dict(build=ref['segment'],video=stem,paired_frames=paired,baseline_frames=int(baseline.sum()),
                   available_frames=len(rows)//2)
        scores.append(row)
        gate = dict(build=ref['segment'],video=stem,paired=len(paired),total=len(rows)//2,
                    limit_px=5,retained_frames=[],baseline_frames=0)
        screened.append(gate)
        if not paired:
            continue
        pixels = {v:np.array([by_view[v][f] for f in paired]) for v in cams}
        recovered = reconstruct(pixels,cams)
        # Score only after forming estimates; truth has a 20 ms offset from video presentation time.
        trial = suite/'candidates/stand-261125410'/ref['trial']
        truth = np.load(trial/'motion.npz')['positions_y_up'][frames*10][:,[1,2,4,5]].reshape(-1,2,2,3)
        error_px = worst_reprojection_error(recovered, pixels, cams)
        keep = error_px <= gate['limit_px']
        gate['retained_frames'] = frames[keep].tolist()
        gate['baseline_frames'] = int((keep & baseline).sum())
        truth_xyz = truth[..., [0,2,1]] * [1,-1,1]
        joint_error = np.linalg.norm(recovered - truth_xyz,axis=-1).mean(axis=(1,2))
        for label,mask in [('retained',keep),('rejected',~keep)]:
            if mask.any():
                gate[label+'_mean_joint_error_m'] = float(joint_error[mask].mean())
        if (keep & baseline).any():
            gated_depth = normalized_depth(recovered[keep],2,baseline[keep],-1)
            ref_depth = normalized_depth(truth[keep],1,baseline[keep],-1)
            gate['depth_mae_thigh_lengths'] = float(abs(gated_depth-ref_depth).mean())
            gate['peak_on_retained_frames'] = float(gated_depth.max())
        if not baseline.any():
            continue
        depth = normalized_depth(truth,1,baseline,-1)
        methods = {v:normalized_depth(p,1,baseline,1) for v,p in pixels.items()}
        methods['stereo'] = normalized_depth(recovered,2,baseline,-1)
        row['paired_truth_peak'] = float(depth.max())
        row['full_truth_peak'] = ref['peak_drop_thigh_lengths']
        row['measurements'] = {v:dict(peak=float(d.max()),peak_video_s=float(times[d.argmax()]),
                                        paired_trajectory_mae=float(abs(d-depth).mean()))
                               for v,d in methods.items()}
(site/'bend-stereo-agreement.json').write_text(json.dumps(screened,indent=2)+'\n')
(site/'bend-stereo-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
for s in scores:
    print(s['build'],s['video'],len(s['paired_frames']),s.get('paired_truth_peak'),s.get('measurements'))
