"""Compare four calibrated camera pairs on identical synthetic wrist trajectories."""
import json
import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / 'ensemble-pilot'))
from triangulation import triangulate


def read(path):
    return json.loads(path.read_text())


parser = argparse.ArgumentParser()
parser.add_argument('--predictions-dir', type=Path, help='Directory containing original.json and rotated.json')
args = parser.parse_args()

views = {}
references = {}
above_shoulder = {}
for rig, folder in [('original', here / 'original-rig'), ('rotated', here)]:
    images = read(folder / 'images.json')
    prediction_path = args.predictions_dir / (rig + '.json') if args.predictions_dir else folder / 'vitpose-predictions.json'
    poses = read(prediction_path)['rows']
    for clip in sorted({frame['clip'] for frame in images.values()}):
        capture = folder / clip / 'capture'
        shots = {(s['view'], s['tick']): s for s in read(capture / 'scene.json')['shots']}
        with np.load(capture / 'mesh.npz') as mesh:
            wrists = mesh['xyz'][:, 0, 20:22]
            shoulders = mesh['xyz'][:, 0, 16:18]
        for key, frame in images.items():
            if frame['clip'] != clip:
                continue
            view, tick = frame['view'], frame['tick']
            shot = shots[view, tick]
            transform = np.array(shot['world_to_camera_cv'])
            matrix = np.array(shot['K']) @ transform[:3]
            camera = np.linalg.inv(transform)[:3, 3]
            for i, side in enumerate(('left', 'right')):
                sample = (clip, shot['source_tick'], side)
                target = wrists[tick, i]
                above_shoulder[sample] = bool(target[2] > shoulders[tick, i, 2])
                np.testing.assert_allclose(references.setdefault(sample, target), target, atol=1e-6)
                pose = poses[key][0] if len(poses[key]) == 1 else {}
                views[sample, rig, view] = matrix, camera, pose.get(side + '_wrist')

rows = []
for sample, target in sorted(references.items()):
    for front, orbit in product(('original', 'rotated'), repeat=2):
        cameras = [views[sample, front, 'front'], views[sample, orbit, 'orbit']]
        rays = [target - center for _, center, _ in cameras]
        cosine = np.dot(*rays) / np.prod([np.linalg.norm(ray) for ray in rays])
        row = dict(clip=sample[0], tick=sample[1], side=sample[2], pair=front+'/'+orbit,
                   angle_deg=float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
                   above_shoulder=above_shoulder[sample], error_cm=None, accepted=False)
        points = [(m, p) for m, _, p in cameras if p is not None]
        estimate = triangulate(points) if len(points) == 2 else None
        if estimate is not None:
            residuals = []
            for matrix, pixel in points:
                projected = matrix @ np.r_[estimate, 1]
                residuals.append(np.linalg.norm(projected[:2]/projected[2] - pixel))
            row.update(error_cm=float(100*np.linalg.norm(estimate-target)),
                       residual_px=float(max(residuals)), accepted=bool(max(residuals)<=3))
        rows.append(row)

def identity(row):
    return row['clip'], row['tick'], row['side']

pairs = sorted({r['pair'] for r in rows})
common = set.intersection(*[{identity(r) for r in rows if r['pair']==pair and r['accepted']}
                             for pair in pairs])
summary = {}
for pair in pairs:
    group = [r for r in rows if r['pair']==pair]
    accepted = [r for r in group if r['accepted']]
    matched = [r['error_cm'] for r in accepted if identity(r) in common]
    summary[pair] = dict(total=len(group), accepted=len(accepted),
                         raised=sum(r['above_shoulder'] for r in group),
                         raised_accepted=sum(r['above_shoulder'] for r in accepted),
                         raised_within_10cm=sum(r['above_shoulder'] and r['error_cm']<=10 for r in accepted),
                         within_10cm=sum(r['error_cm']<=10 for r in accepted),
                         median_angle_deg=float(np.median([r['angle_deg'] for r in group])),
                         common_accepted=len(matched),
                         common_median_cm=float(np.median(matched)) if matched else None)
((args.predictions_dir or here)/'paired-camera-depth.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=2)+'\n')
print(json.dumps(summary, indent=2))
