"""Recover ankle positions from the frozen two-camera torso associations."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root / name).read_text())

tracks = []
for view, track_file in [('orbit', 'orbit-tracks'), ('handheld', 'handheld-established')]:
    source = {}
    for row in read(f'rehearsal-{view}-detections.json'):
        offset = int(row['stream'].split('-')[1])
        for pose in row['poses']:
            points = np.array(pose)
            points[:, 0] += offset
            source[row['tick'], points[[11,12,23,24]].tobytes()] = points[[27,28]]
    lookup = {}
    for frame in read(f'rehearsal-{track_file}.json'):
        for person in frame['tracks']:
            lookup[frame['tick'], person['id']] = source[frame['tick'], np.array(person['torso']).tobytes()]
    tracks.append(lookup)
data = np.load(root.parent / 'training.npz')
room = list(data['rooms']).index('rehearsal')
cams = [list(data['cameras']).index(c) for c in ['WideOrbit','Handheld']]
P = (data['K'][room] @ data['cv'][room])[:, cams]
rows = []
for pair in read('rehearsal-forward-identities.json'):
    tick = pair['tick']
    poses = [tracks[i][tick,pair[k]] for i,k in enumerate(['orbit','handheld'])]
    for joint, points in zip(['left_ankle','right_ankle'],zip(*poses)):
        if min(pt[2] for pt in points) < 0.5:
            continue
        A = []
        for (u,v,_), p in zip(points,P[tick]):
            A.extend([u*p[2]-p[0], v*p[2]-p[1]])
        h = np.linalg.svd(A)[2][-1]
        if np.any(P[tick,:,2] @ (h/h[3]) <= 0):
            continue
        rows.append(dict(tick=tick, identity=pair['identity'], joint=joint, world_m=(h[:3]/h[3]).tolist()))
(root/'rehearsal-observed-ankles.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
