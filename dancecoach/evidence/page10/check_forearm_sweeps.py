"""Compare shoulder-relative and elbow-relative crossings in normalized arm units."""
import json
from pathlib import Path

import numpy as np

from infer_wave_tracker import arm_relative_events

here = Path(__file__).resolve().parent
lab = here.parents[1]
captures = lab / 'motiongpt/standing-set/candidates'
calibration = captures / 'right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
cameras = json.loads(calibration.read_text())['views']


def project(xyz, camera):
    mat = np.asarray(camera['projection']) @ camera['world_to_camera']
    clip = xyz @ mat[:, :3].T + mat[:, 3]
    return (1 + clip[:, :, :2] / clip[:, :, 3:] * [1, -1]) * np.asarray(camera['resolution']) / 2


def compare(xyz, pixels):
    return {name: arm_relative_events(xyz, pixels, relative_to_elbow=elbow)
            for name, elbow in [('shoulder', False), ('elbow', True)]}


report = {'physics': [], 'rgb': {}}
for bank in ('', 'transfer-', 'distinct-'):
    suite = lab / f'site/6/proportioned-basics-d675-{bank}quadratic-lean.json'
    for trial in json.loads(suite.read_text())['trials']:
        with np.load(lab / 'motiongpt' / trial['trial'] / 'motion.npz') as motion:
            joints = motion['positions_y_up'][:, :, [0, 2, 1]].copy()
        joints[:, :, 1] *= -1
        right = joints[:, [17, 19, 21]]
        row = compare(right, {v: project(right, c) for v, c in cameras.items()})
        # Left-arm evidence is available only on the physical reference trajectory.
        left = joints[:, [16, 18, 20]]
        left_record = arm_relative_events(left, {v: project(left, c) for v, c in cameras.items()},
                                         relative_to_elbow=True)
        row.update(skill=trial['skill'], build=trial['build'], trial=trial['trial'],
                   bank=suite.name, left_reference_cycles=left_record['complete_cycles'])
        report['physics'].append(row)

for name in ('wave', 'raise', 'stand', 'bend'):
    with np.load(here / f'control-{name}-with-raise-predictions.npz') as data:
        report['rgb'][name] = compare(data['xyz'], {v: data[v] for v in cameras})
with np.load(here / 'wave-kernel-with-raise-predictions.npz') as data:
    report['rgb']['long_wave'] = compare(data['451'], {v: data[f'451_{v}_pixels'] for v in cameras})

(here / 'forearm-sweep-results.json').write_text(json.dumps(report, indent=2) + '\n')
for row in report['physics']:
    print(row['skill'], row['build'], row['shoulder']['complete_cycles'],
          row['elbow']['complete_cycles'], row['left_reference_cycles'])
for name, row in report['rgb'].items():
    print(name, row['shoulder']['complete_cycles'], row['elbow']['complete_cycles'])
