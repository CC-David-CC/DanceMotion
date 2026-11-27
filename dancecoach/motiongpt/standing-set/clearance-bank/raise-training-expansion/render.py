"""Render synchronized training frames spanning each qualified actuated raise."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from capture import capture, template

images = {}
from raise_labels import measure


def render(row, clip, trajectory, scale, yaw):
    folder = here/clip
    folder.mkdir(exist_ok=True)
    with np.load(trajectory) as motion:
        ticks = np.arange(0, len(motion['time_s']), 4)
    shots = []
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
    for view in ('front', 'orbit'):
        shot = next(sh for sh in template['shots'] if sh['view']==view)
        shots.append(dict(shot, world_to_camera_cv=(shot['world_to_camera_cv'] @ rotation).tolist()))
    capture(folder, trajectory, dict(**row, yaw_deg=yaw), body_scale=scale, camera_shots=shots, source_ticks=ticks)
    for shot in json.loads((folder/'capture/scene.json').read_text())['shots']:
        view, tick = shot['view'], shot['tick']
        path = folder/'capture'/view/f'{tick:04d}.png'
        assert path.stat().st_size > 0
        name = hashlib.sha256(str(path.relative_to(here)).encode()).hexdigest()+'.png'
        images[name] = dict(clip=clip, view=view, tick=tick, source_tick=shot['source_tick'])
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument('--scaled-only', action='store_true')
group.add_argument('--new-only', action='store_true')
args = parser.parse_args()
inventory = json.loads((here.parent/'inventory.json').read_text())
for row in ([] if args.new_only else inventory):
    if row['split'] != 'train' or row['duplicate_of']:
        continue
    source = here.parent/f"clearance-{row['seed']}"
    for scale, yaw in ((0.9, -20), (1.1, 20)):
        for path in source.glob(f'standing-controller-50hz-d450-world-arms2x-body{scale}-*-scaled-gains-com-ankles/motion.npz'):
            with np.load(path) as data:
                realized = measure(data['positions_y_up'], 50)
                if realized['sides'] != [row['side']] or not (data['ground_normal_N_left_right_other'][:,:2].sum(1)>0).all():
                    continue
            render(dict(seed=row['seed'], scale=scale, trajectory=str(path.relative_to(here.parent)),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), realized=realized),
                   f"{source.name}-body{scale}", path, scale, yaw)
if not args.scaled_only:
    for row in json.loads((here/'results.json').read_text()):
        if row['qualified']:
            clip = f"raise-training-{row['seed']}"
            trajectory = here/clip/'standing-controller-50hz-d450-world-arms2x/motion.npz'
            render(row, clip, trajectory, 1., (row['seed'] % 5 - 2)*10)
    for row in json.loads((here/'retracked.json').read_text()):
        if row['qualified']:
            render(row, f"raise-training-{row['seed']}-chest", here/row['trajectory'],
                   1., (row['seed'] % 5 - 2)*10)
manifest = 'scaled-images.json' if args.scaled_only else 'new-images.json' if args.new_only else 'images.json'
(here/manifest).write_text(json.dumps(images))
print(len(images), 'training images')
