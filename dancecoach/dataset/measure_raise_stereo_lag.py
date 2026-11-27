"""Measure stale-frame stereo error for the two illustrated stationary cameras."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'observer/single_view'))
from triangulate import reconstruct

folder = here / 'raise-471-projections'
source = folder / 'arm-projections.npz'
with np.load(source) as saved:
    ids = list(saved['camera_ids'])
    views = {name: saved['pixels'][ids.index(name)] for name in ('cam-0488', 'cam-0662')}
    truth = saved['world_arm_xyz_m']
    times = saved['video_s']
assert np.allclose(np.diff(times), .02)
cameras = {}
for name in views:
    capture = json.loads((folder / name / 'capture.json').read_text())
    assert capture['design']['path'] == 'stationary'
    size = capture['design']['resolution_px']
    assert np.all((views[name] >= 0) & (views[name] < size))
    cameras[name] = dict(resolution=size, projection=capture['projection'],
                         world_to_camera=capture['samples'][0]['world_to_camera'])

def height(xyz):
    return (xyz[:, 2, 2] - xyz[:, 0, 2]) / np.linalg.norm(np.diff(xyz, axis=1), axis=2).sum(axis=1)

# Score the same primary times for every delay, without wrapping or filling the clip start.
frames = np.arange(4, len(times))
world_height = height(truth[frames])
estimates = {}
scores = []
for primary, secondary in (tuple(views), tuple(reversed(views))):
    for lag in range(5):
        xyz = reconstruct(dict(front=views[primary][frames], oblique=views[secondary][frames-lag]),
                          dict(front=cameras[primary], oblique=cameras[secondary]))
        estimates[f'{primary}_secondary_lag_{lag}'] = xyz
        wrist_error = np.linalg.norm(xyz[:, 2] - truth[frames, 2], axis=1)
        heights = height(xyz)
        peak = int(heights.argmax())
        if lag == 0:
            assert np.linalg.norm(xyz-truth[frames],axis=2).max() < 1e-5
        scores.append(dict(primary=primary, delayed=secondary, lag_frames=lag,
                           wrist_p95_cm=float(100*np.percentile(wrist_error,95)),
                           wrist_max_cm=float(100*wrist_error.max()),
                           projected_to_3d_sign_errors=int(np.sum((heights>0)!=(world_height>0))),
                           peak_height_arm_lengths=float(heights[peak]),
                           peak_frame=int(frames[peak]), peak_video_s=float(times[frames[peak]])))
# Drop isolated secondary observations deterministically, then compare only the missing instants.
rng = np.random.default_rng(471)
missing = np.array([rng.integers(start, start+10) for start in range(5,len(times)-11,13)])
drop_cases = []
for primary, secondary in (tuple(views), tuple(reversed(views))):
    for method, pixels in [('reuse previous',views[secondary][missing-1]),
                           ('bracket interpolation',(views[secondary][missing-1]+views[secondary][missing+1])/2)]:
        xyz = reconstruct(dict(front=views[primary][missing], oblique=pixels),
                          dict(front=cameras[primary], oblique=cameras[secondary]))
        estimates[f'{primary}_drops_{method.replace(" ","_")}'] = xyz
        wrist_cm = 100*np.linalg.norm(xyz[:,2]-truth[missing,2],axis=1)
        drop_cases.append(dict(primary=primary,missing_camera=secondary,method=method,
                               future_sample_wait_ms=20 if method=='bracket interpolation' else 0,
                               wrist_p95_cm=float(np.percentile(wrist_cm,95)), wrist_max_cm=float(wrist_cm.max())))
np.savez_compressed(folder/'stereo-lag-trajectories.npz', primary_frames=frames, dropped_frames=missing, **estimates)
report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              basis='Exact projected shoulder, elbow and wrist with supplied stationary calibration. Delays injected only at observation pairing.',
              fps=50, samples_per_case=len(frames), world_peak_frame=int(frames[world_height.argmax()]),
              world_peak_height_arm_lengths=float(world_height.max()), cases=scores, isolated_dropped_frames=missing.tolist(), drop_cases=drop_cases)
(folder/'stereo-lag.json').write_text(json.dumps(report,indent=2)+'\n')
for case in scores:
    print(case['primary'],case['lag_frames'],round(case['wrist_p95_cm'],3),round(case['wrist_max_cm'],3),case['peak_frame'])
