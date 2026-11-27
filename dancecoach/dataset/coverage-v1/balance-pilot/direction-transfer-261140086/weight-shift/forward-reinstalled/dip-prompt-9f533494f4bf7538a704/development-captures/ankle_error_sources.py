"""Replace individual RGB ankle estimates with their exact projections on matched frames."""
import json
from pathlib import Path

import numpy as np
from stereo_lag import camera_rays, triangulate

root = Path(__file__).resolve().parent
records = json.loads((root/'mediapipe-ankles.json').read_text())['records']
predictions = {(r['frame'],r['stream']):r['ankles'][0] for r in records}
ticks = np.array([i for i in range(0,501,10) if all(predictions[i,s] is not None for s in 'AB')])
pixels = np.array([[predictions[i,s] for s in 'AB'] for i in ticks])
with np.load(root/'261140086-0/mri-small/training.npz') as pack:
    room = pack['rooms'].tolist().index('studio')
    cameras = [pack['cameras'].tolist().index(c) for c in ('Fixed','LowDolly')]
    joint = pack['joint_names'].tolist().index('left_ankle')
    truth = pack['xyz'][ticks,joint]
    cv = pack['cv'][room][ticks][:,cameras]
    intrinsics = pack['K'][room][ticks][:,cameras]
    exact = pack['joints_rgb_px'][room][ticks][:,cameras,joint]*6
result = {}
index = np.arange(len(ticks))
for label, predicted in [('both_exact',[]),('fixed_prediction',[0]),('moving_prediction',[1]),('both_predictions',[0,1])]:
    points = exact.astype(float)
    points[:,predicted] = pixels[:,predicted]
    origins, rays = camera_rays(points,cv,intrinsics)
    xyz = triangulate(origins,rays,index,index,0,1)
    errors = 1000*np.linalg.norm(xyz-truth,axis=1)
    result[label] = dict(frames=len(ticks), median_mm=float(np.median(errors)), p95_mm=float(np.percentile(errors,95)))
assert result['both_exact']['p95_mm'] < .01
prior = json.loads((root/'mediapipe-stereo-score.json').read_text())
np.testing.assert_allclose(result['both_predictions']['median_mm'],prior['median_mm'])
(root/'ankle-error-sources.json').write_text(json.dumps(result,indent=2)+'\n')

sensitivity = {}
for c,name in enumerate(('Fixed','LowDolly')):
    derivatives = []
    for axis in range(2):
        estimates = []
        for sign in (-1,1):
            displaced = exact.astype(float)
            displaced[:,c,axis] += sign
            origins,rays = camera_rays(displaced,cv,intrinsics)
            estimates.append(triangulate(origins,rays,index,index,0,1))
        derivatives.append(500*(estimates[1]-estimates[0]))
    jacobian = np.stack(derivatives,axis=-1)
    principal = np.linalg.svd(jacobian,compute_uv=False)[:,0]
    residual = pixels[:,c]-exact[:,c]
    linear_mm = np.linalg.norm((jacobian @ residual[...,None])[...,0],axis=1)
    sensitivity[name] = dict(frames=len(ticks),median_largest_mm_per_pixel=float(np.median(principal)),
                             median_detector_error_px=float(np.median(np.linalg.norm(residual,axis=1))),
                             median_linearized_error_mm=float(np.median(linear_mm)))
(root/'ankle-pixel-sensitivity.json').write_text(json.dumps(sensitivity,indent=2)+'\n')
