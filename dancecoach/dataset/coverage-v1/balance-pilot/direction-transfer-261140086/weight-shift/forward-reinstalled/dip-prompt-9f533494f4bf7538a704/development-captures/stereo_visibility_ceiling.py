"""Measure simultaneous left-foot support from all views and from baseline-selected subsets."""
import itertools
import json
from pathlib import Path

import numpy as np


def summarize(root):
    rooms = {}
    for path in sorted(root.glob('*/*/*/shoe-surfaces.npz')):
        with np.load(path) as z:
            ankle = z['joints'].tolist().index('left_ankle')
            names = z['cameras'].tolist()
            visible = z['local_weight'][:, :, ankle] >= .5
            rooms.setdefault(path.parent.name, {})[path.parents[1].name] = dict(zip(names, visible.T))
    rows = []
    for room, rigs in rooms.items():
        base = rigs['mri-baseline']
        for size in (2, 3, 4, 8):
            def stereo(views, chosen):
                return np.sum([views[camera] for camera in chosen], axis=0) >= 2
            chosen = min(itertools.combinations(sorted(base), size), key=lambda cams: -int(stereo(base,cams).sum()))
            for rig, views in rigs.items():
                ok = stereo(views, chosen)
                edges = np.flatnonzero(np.diff(np.r_[False, ~ok, False]))
                gaps = edges.reshape(-1,2)
                rows.append(dict(room=room,rig=rig, cameras=chosen, stereo_frames=int(ok.sum()), frames=len(ok),
                                 longest_gap_frames=int(max((b-a for a,b in gaps), default=0))))
    assert len(rows)==24 and all(r['frames']==501 for r in rows)
    return rows


if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    (root/'stereo-visibility-ceiling.json').write_text(json.dumps(summarize(root),indent=2)+'\n')
