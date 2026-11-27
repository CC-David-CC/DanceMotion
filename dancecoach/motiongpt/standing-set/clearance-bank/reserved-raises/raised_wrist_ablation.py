"""Evaluate frozen wrist predictions with each view replaced by its saved Blender target."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / 'ensemble-pilot'))
from triangulation import triangulate


def read(path):
    return json.loads(path.read_text())


def evaluate(points, target):
    if any(pixel is None for _, pixel in points):
        return dict(outcome='missing')
    estimate = triangulate(points)
    if estimate is None:
        return dict(outcome='invalid')
    residuals = []
    for matrix, pixel in points:
        projected = matrix @ np.r_[estimate, 1]
        residuals.append(np.linalg.norm(projected[:2] / projected[2] - pixel))
    residual = float(max(residuals))
    error = float(100 * np.linalg.norm(estimate - target))
    return dict(outcome='rejected' if residual > 3 else 'inaccurate' if error > 10 else 'pass',
                error_cm=error, residual_px=residual)


baseline = [r for r in read(here / 'paired-camera-depth.json')['rows'] if r['above_shoulder']]
observations = {}
diagnostics = []
for rig, folder in [('original', here / 'original-rig'), ('rotated', here)]:
    index = {(r['clip'], r['view'], r['tick']): k for k, r in read(folder/'images.json').items()}
    predictions = read(folder/'vitpose-predictions.json')['rows']
    for clip in sorted({r['clip'] for r in baseline}):
        capture = folder / clip / 'capture'
        shots = read(capture/'scene.json')['shots']
        with np.load(capture/'mesh.npz') as mesh:
            positions = mesh['xyz'][:, 0]
        for view in ('front', 'orbit'):
            targets = np.load(capture/f'{view}-targets.npy')[:, 0]
            for shot in (s for s in shots if s['view'] == view):
                tick = shot['tick']
                key = index[clip, view, tick]
                people = predictions[key]
                for offset, side in enumerate(('left', 'right')):
                    wrist = 20 + offset
                    world = positions[tick, wrist]
                    if world[2] <= positions[tick, 16+offset, 2]:
                        continue
                    pixel = people[0].get(side+'_wrist') if len(people) == 1 else None
                    reference = targets[tick, wrist]
                    sample = clip, shot['source_tick'], side
                    matrix = np.array(shot['K']) @ np.array(shot['world_to_camera_cv'])[:3]
                    observations[sample, rig, view] = matrix, pixel, reference, world
                    diagnostics.append(dict(clip=clip, source_tick=sample[1], side=side, rig=rig,
                        view=view, image_key=key, people=len(people),
                        pixel_error=None if pixel is None else float(np.linalg.norm(pixel-reference))))

rows = []
for r in baseline:
    sample = r['clip'], r['tick'], r['side']
    front, orbit = r['pair'].split('/')
    cameras = [observations[sample, front, 'front'], observations[sample, orbit, 'orbit']]
    np.testing.assert_allclose(cameras[0][3], cameras[1][3], atol=1e-6)
    modes = {}
    for a, b in product(('prediction', 'reference'), repeat=2):
        points = [(m, ref if mode == 'reference' else pixel)
                  for (m, pixel, ref, _), mode in zip(cameras, (a,b))]
        modes[a+'/'+b] = evaluate(points, cameras[0][3])
    assert (modes['prediction/prediction']['outcome']=='pass') == (r['accepted'] and r['error_cm']<=10)
    assert modes['reference/reference']['error_cm'] < .01
    rows.append(dict(clip=sample[0], tick=sample[1], side=sample[2], pair=r['pair'], modes=modes))
summary = {pair: {mode: sum(r['modes'][mode]['outcome']=='pass' for r in rows if r['pair']==pair)
                  for mode in rows[0]['modes']} for pair in sorted({r['pair'] for r in rows})}
(here/'raised-wrist-ablation.json').write_text(json.dumps(dict(summary=summary, views=diagnostics, rows=rows), indent=2)+'\n')
print(summary)
for rig, view in product(('original','rotated'), ('front','orbit')):
    values = [d['pixel_error'] for d in diagnostics if (d['rig'], d['view'])==(rig,view)]
    print(rig, view, values)
