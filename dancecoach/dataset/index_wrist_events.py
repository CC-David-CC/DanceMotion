"""Index measured wrist crossings on unique sources and the two-build evaluation bank."""
import hashlib
import json
from pathlib import Path

import numpy as np

dataset = Path(__file__).resolve().parent
root = dataset.parent
bank = root / 'motiongpt/standing-set/frozen-bank-02'


def intervals(mask):
    edges = np.diff(mask.astype(int), prepend=0, append=0)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def events(pose, times):
    rows = []
    for side, shoulder, elbow, wrist in [('left', 16, 18, 20), ('right', 17, 19, 21)]:
        arm = (np.linalg.norm(pose[:, elbow] - pose[:, shoulder], axis=1)
               + np.linalg.norm(pose[:, wrist] - pose[:, elbow], axis=1))
        if not np.all(np.isfinite(arm) & (arm > 0)):
            raise ValueError('Invalid arm length')
        rise = (pose[:, wrist, 1] - pose[:, shoulder, 1]) / arm
        above_head = (pose[:, wrist, 1] - pose[:, 15, 1]) / arm
        for first, stop in intervals(rise > 0):
            span = slice(first, stop)
            peak = first + np.argmax(rise[span])
            rows.append(dict(side=side, first_s=times[first], last_s=times[stop-1],
                observed_rise_and_return=bool(first > 0 and stop < len(times)),
                peak_s=times[peak], peak_arm_lengths=rise[peak],
                peak_above_head_joint_arm_lengths=above_head[span].max(),
                above_head_joint_samples=int(np.count_nonzero(above_head[span] > 0))))
    return rows


groups = json.loads((dataset/'motion-source-groups.json').read_text())
sources = {}
for digest, members in groups.items():
    record = root / members[0]['record']
    with np.load(record.with_name('motion.npz')) as motion:
        pose = np.ascontiguousarray(motion['positions_y_up'], dtype='<f8')
    fps = json.loads(record.read_text())['fps']
    header = json.dumps([fps, list(pose.shape)], separators=(',', ':')).encode()
    if hashlib.sha256(header+b'\n'+pose.tobytes()).hexdigest() != digest:
        raise ValueError(f'Stale source index for {record}')
    sources[digest] = events(pose, np.arange(len(pose))/fps)

trials = []
for row in json.loads((bank/'scores.json').read_text()):
    digest = row['trajectory_sha256']
    if digest not in sources:
        raise ValueError(f'Missing source for {row["clip"]}')
    for trial in row['trials']:
        path = bank / row['clip'] / trial['run'] / 'motion.npz'
        with np.load(path) as motion:
            observed = events(motion['positions_y_up'], motion['time_s'])
        trials.append(dict(source=digest, trajectory=str(path.relative_to(root)),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(), events=observed))
result = dict(method='Positive world-up wrist height relative to the same-side shoulder, divided by instantaneous shoulder-elbow plus elbow-wrist length. Each interval includes the first and last positive samples. Head reference is joint 15. Single samples are retained.', sources=sources, simulated_trials=trials)
(dataset/'wrist-events.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
