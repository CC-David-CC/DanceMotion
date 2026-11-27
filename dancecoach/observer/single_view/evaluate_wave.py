"""Evaluate frozen raise-trained models on the distinct supported wave trajectory."""
import argparse
import json
import numpy as np
from benchmark import folder, standing, observations, source_id
from triangulate import reconstruct

parser = argparse.ArgumentParser()
parser.add_argument('--seed',type=int,default=261125420)
seed = parser.parse_args().seed
candidate = standing/f'candidates/right-wave-{seed}' 
trial = candidate/'standing-controller-50hz-d450'
training = ['raise-left','raise-right','candidates/raise-left-261125470','candidates/raise-right-261125471']
training.extend(f'candidates/right-wave-{s}' for s in (261125453,261125481,261125482,261125483))
assert source_id(candidate) not in {source_id(standing/s) for s in training}
cal = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
with np.load(trial/'motion.npz') as a:
    p = a['positions_y_up']
    wrist = p[:,21][:,[0,2,1]].copy()
    wrist[:,1] *= -1
    truth_height = p[:,21,1]-p[:,17,1]
    times = a['time_s']
    loads = a['ground_normal_N_left_right_other']
    supported = bool(np.all(loads[:,:2].sum(1)>0) and np.all(loads[:,2]==0))
report = dict(source=source_id(candidate),frames=len(times),sampled_sole_support=supported,true_peak_m=float(truth_height.max()),models={})
for name in ('azimuth-both','four-sources','five-sources','eight-sources'):
    with np.load(folder/f'{name}-weights.npz') as m:
        pixels = {cam: ((x-m['mean'])@m['coef']+m['intercept']).reshape(y.shape)
                  for cam,x,y in observations(trial/'paired.mp4',trial)}
    xyz = reconstruct(pixels,cal['views'])
    error = np.linalg.norm(xyz[:,3]-wrist,axis=1)
    height = xyz[:,3,2]-xyz[:,1,2]
    report['models'][name] = dict(mean_wrist_error_m=float(error.mean()),p95_wrist_error_m=float(np.percentile(error,95)),
                                  peak_height_m=float(height.max()),peak_time_error_s=float(times[height.argmax()]-times[truth_height.argmax()]))
    np.savez_compressed(trial/f'{name}-wave-evaluation.npz',**pixels,xyz_blender_m=xyz)
(folder/('wave-transfer.json' if seed==261125420 else f'wave-transfer-{seed}.json')).write_text(json.dumps(report,indent=2)+'\n')
print(report)
