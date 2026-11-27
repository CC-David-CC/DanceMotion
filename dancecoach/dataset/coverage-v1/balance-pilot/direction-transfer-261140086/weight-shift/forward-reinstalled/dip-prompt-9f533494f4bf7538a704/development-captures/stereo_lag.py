"""Measure two-view timing error using exact labels and calibration at each exposure."""
import itertools
import json
from pathlib import Path

import numpy as np


def camera_rays(pixels, cv, intrinsics):
    ray = np.linalg.solve(intrinsics, np.concatenate((pixels, np.ones_like(pixels[..., :1])), axis=-1)[..., None])
    inv = cv[..., :3].swapaxes(-1, -2)
    direction = (inv @ ray)[..., 0]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    origin = -(inv @ cv[..., 3:])[..., 0]
    return origin, direction


def triangulate(origin, direction, i, j, a, b):
    u, v = direction[i, a], direction[j, b]
    delta = origin[j, b] - origin[i, a]
    dot = (u*v).sum(1)
    if np.any(1-dot**2 < 1e-10):
        raise ValueError('Degenerate stereo rays')
    s = ((delta*u).sum(1)-dot*(delta*v).sum(1))/(1-dot**2)
    t = s*dot-(delta*v).sum(1)
    estimate = (origin[i, a]+s[:, None]*u+origin[j, b]+t[:, None]*v)/2
    return estimate


def measure(folder):
    records = []
    for pack in sorted(folder.glob('*/*/training.npz')):
        with np.load(pack) as z:
            ankle = z['joint_names'].tolist().index('left_ankle')
            truth = z['xyz'][:, ankle]
            for room, name in enumerate(z['rooms']):
                pixels = z['joints_rgb_px'][room, :, :, ankle]
                cv = z['cv'][room]
                origin, direction = camera_rays(pixels, cv, z['K_rgb'][room])
                for lag in range(5):
                    errors = []
                    for a, b in itertools.permutations(range(len(z['cameras'])), 2):
                        i = np.arange(4, len(truth))
                        estimate = triangulate(origin, direction, i, i-lag, a, b)
                        errors.extend(np.linalg.norm(estimate-truth[i], axis=1)*1000)
                    records.append(dict(rig=pack.parent.name, room=str(name), lag_frames=lag, observations=len(errors),
                                        p95_mm=float(np.percentile(errors,95)), max_mm=float(np.max(errors))))
    assert len(records)==30 and max(r['max_mm'] for r in records if not r['lag_frames']) < .1
    return records


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    (folder/'stereo-lag.json').write_text(json.dumps(measure(folder), indent=2)+'\n')
