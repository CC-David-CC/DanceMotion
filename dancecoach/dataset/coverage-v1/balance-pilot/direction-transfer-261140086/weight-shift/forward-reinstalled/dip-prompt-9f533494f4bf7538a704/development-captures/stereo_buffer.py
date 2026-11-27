"""Replay delayed delivery on a common 50 Hz capture clock. Score at a fixed display deadline."""
from pathlib import Path
import argparse
import itertools
import json

import numpy as np

from stereo_lag import camera_rays, triangulate


def evaluate(folder, visible_only=False):
    rng = np.random.default_rng(726)
    rows = []
    for pack in sorted(folder.glob('*/*/training.npz')):
        with np.load(pack) as z:
            joint = z['joint_names'].tolist().index('left_ankle')
            truth = z['xyz'][:, joint]
            ticks = np.arange(len(truth))
            np.testing.assert_allclose(z['time_s'] - z['time_s'][0], ticks / 50)
            for room, name in enumerate(z['rooms']):
                origin, direction = camera_rays(z['joints_rgb_px'][room, :, :, joint], z['cv'][room], z['K_rgb'][room])
                visible = np.ones(direction.shape[:2], dtype=bool)
                if visible_only:
                    with np.load(pack.parent/str(name)/'shoe-surfaces.npz') as surfaces:
                        np.testing.assert_array_equal(surfaces['cameras'], z['cameras'])
                        np.testing.assert_array_equal(surfaces['time_s'], z['time_s'])
                        ankle = surfaces['joints'].tolist().index('left_ankle')
                        visible = surfaces['local_weight'][:, :, ankle] >= .5
                arrives = ticks + rng.integers(1, 5, len(ticks))
                arrives[rng.random(len(ticks)) < .05] = len(ticks) + 100
                for buffer in (0, 4, 6):
                    errors = []
                    missing = interpolated = 0
                    for a, b in itertools.permutations(range(direction.shape[1]), 2):
                        pairs = triangulate(origin, direction, ticks, ticks, a, b)
                        usable = visible[:, a] & visible[:, b]
                        for i in ticks:
                            available = ticks[usable & (arrives <= i + buffer)]
                            before = available[available <= i]
                            after = available[available >= i]
                            if not len(before) or not len(after) or after[0]-before[-1] > 3:
                                missing += 1
                                continue
                            left, right = before[-1], after[0]
                            w = (i-left)/(right-left) if right > left else 0
                            interpolated += int(right > left)
                            est = (1-w)*pairs[left] + w*pairs[right]
                            errors.append(1000*np.linalg.norm(est-truth[i]))
                    rows.append(dict(room=str(name), rig=pack.parent.name, buffer_ms=20*buffer, emitted=len(errors),
                                     missing=missing, interpolated=interpolated, p95_mm=float(np.percentile(errors,95)) if errors else None,
                                     max_mm=float(max(errors)) if errors else None))
    assert len(rows)==18 and all(r['emitted']+r['missing']==56*501 for r in rows)
    return rows


if __name__=='__main__':
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visible-only', action='store_true')
    visible_only = parser.parse_args().visible_only
    output = 'stereo-buffer-visible.json' if visible_only else 'stereo-buffer.json'
    (folder/output).write_text(json.dumps(evaluate(folder, visible_only), indent=2)+'\n')
