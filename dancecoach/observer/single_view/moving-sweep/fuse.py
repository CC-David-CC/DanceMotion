"""Triangulate the held-out raise with a moving camera and a fixed oblique camera."""
import json
from pathlib import Path
import numpy as np

sweep = Path(__file__).resolve().parent
observer = sweep.parent
trial = observer.parents[1]/'motiongpt/standing-set/held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
cal = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
path = json.loads((sweep/'camera-and-labels.json').read_text())
fixed = cal['views']['oblique']
projection = np.array(cal['views']['front']['projection'])
moving_matrices = projection @ np.linalg.inv(np.array([s['world_from_camera'] for s in path]))
fixed_matrix = np.array(fixed['projection']) @ np.array(fixed['world_to_camera'])
joints = [16,17,20,21]
with np.load(trial/'motion.npz') as data:
    truth = data['positions_y_up'][:,joints][:,:,[0,2,1]].copy()
    truth[:,:,1] *= -1
    times = data['time_s']
assert [s['frame'] for s in path] == list(range(1,len(times)+1))
np.testing.assert_allclose(times,cal['time_s'])
report = {}
for name in ('exact','estimated'):
    if name == 'exact':
        moving_pixels = np.array([s['pixels'] for s in path])
        fixed_pixels = np.array(fixed['pixels'])[:,joints]
    else:
        moving_pixels = np.load(sweep/'azimuth-predictions.npy')
        fixed_pixels = np.load(observer/'azimuth-oblique-predictions.npy')
    poses = []
    for matrix, a, b in zip(moving_matrices,moving_pixels,fixed_pixels,strict=True):
        equations = []
        for camera, pixel in ((matrix,a),(fixed_matrix,b)):
            x,y = pixel.T/160-1
            equations.extend((x[:,None]*camera[3]-camera[0],-y[:,None]*camera[3]-camera[1]))
        _,_,vh = np.linalg.svd(np.stack(equations,axis=1))
        point = vh[:,-1]
        poses.append(point[:,:3]/point[:,3:])
    xyz = np.stack(poses)
    error = np.linalg.norm(xyz-truth,axis=2)
    if name == 'exact':
        assert error.max()<1e-4
    height = xyz[:,3,2]-xyz[:,1,2]
    report[name] = dict(max_error_m=float(error.max()),mean_right_wrist_error_m=float(error[:,3].mean()),
                        peak_height_m=float(height.max()),peak_time_s=float(times[height.argmax()]))
    np.save(sweep/f'{name}-fused-world-m.npy',xyz)
(sweep/'fusion-results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
