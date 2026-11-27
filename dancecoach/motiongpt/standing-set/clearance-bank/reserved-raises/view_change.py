"""Measure spurious one-view retry changes when only the camera moved."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent


def projected_rise(points):
    arm = np.asarray(points)
    if arm.shape != (3, 2) or not np.isfinite(arm).all():
        return None
    if (arm < 0).any() or (arm > [640, 480]).any():
        return None
    segments = np.linalg.norm(np.diff(arm, axis=0), axis=1)
    if segments.min() < 2:
        return None
    return float((arm[0, 1] - arm[2, 1]) / segments.sum())


def read_layout(folder):
    poses = json.loads((folder / 'vitpose-predictions.json').read_text())['rows']
    manifest = json.loads((folder / 'images.json').read_text())
    result = {}
    for key, frame in manifest.items():
        clip, view, tick = (frame[field] for field in ('clip', 'view', 'tick'))
        capture = folder / clip / 'capture'
        shots = json.loads((capture / 'scene.json').read_text())['shots']
        shot, = (s for s in shots if s['view'] == view and s['tick'] == tick)
        targets = np.load(capture / f'{view}-targets.npy')[tick, 0]
        for side, indices in [('left', [16, 18, 20]), ('right', [17, 19, 21])]:
            joints = [side + '_' + part for part in ('shoulder', 'elbow', 'wrist')]
            people = poses[key]
            measured = None
            if len(people) == 1 and all(j in people[0] for j in joints):
                measured = projected_rise([people[0][j] for j in joints])
            result[clip, view, shot['source_tick'], side] = dict(
                observed=measured, reference=projected_rise(targets[indices]), image_key=key)
    return result


original = read_layout(here / 'original-rig')
rotated = read_layout(here)
assert original.keys() == rotated.keys()
rows = []
for key, first in original.items():
    second = rotated[key]
    row = dict(zip(('clip', 'view', 'source_tick', 'side'), key), original=first, rotated=second)
    for label in ('reference', 'observed'):
        a, b = first[label], second[label]
        row[label + '_change'] = None if a is None or b is None else b - a
    rows.append(row)

summary = {}
for label in ('reference', 'observed'):
    magnitudes = [abs(r[label + '_change']) for r in rows if r[label + '_change'] is not None]
    summary[label] = dict(paired=len(magnitudes), total=len(rows), median=float(np.median(magnitudes)),
                          maximum=max(magnitudes), over_0_1=sum(x > .1 for x in magnitudes))
report = dict(units='projected arm lengths', camera_rotation_degrees=dict(front=24, orbit=-16),
              summary=summary, rows=rows)
(here / 'view-change.json').write_text(json.dumps(report, indent=2) + '\n')
print(summary)

# Show the largest discrepancy on the actual held-out camera frames.
from PIL import Image, ImageDraw, ImageFont

worst = max((r for r in rows if r['observed_change'] is not None),
            key=lambda r: abs(r['observed_change']))
panel = Image.new('RGB', (840, 392), '#18222a')
draw = ImageDraw.Draw(panel)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
for i, (label, folder) in enumerate([('original', here / 'original-rig'), ('rotated', here)]):
    item = worst[label]
    key = item['image_key']
    record = json.loads((folder / 'images.json').read_text())[key]
    tick, view = record['tick'], record['view']
    capture = folder / record['clip'] / 'capture'
    image = Image.open(capture / view / f'{tick:04}.png').convert('RGB')
    pose, = json.loads((folder / 'vitpose-predictions.json').read_text())['rows'][key]
    side = worst['side']
    estimate = [tuple(pose[side + '_' + part]) for part in ('shoulder', 'elbow', 'wrist')]
    joints = [16, 18, 20] if side == 'left' else [17, 19, 21]
    truth = list(map(tuple, np.load(capture / f'{view}-targets.npy')[tick, 0, joints]))
    overlay = ImageDraw.Draw(image)
    for points, color in [(truth, 'cyan'), (estimate, 'yellow')]:
        overlay.line(points, fill=color, width=2)
        for x, y in points:
            overlay.ellipse((x-3,y-3,x+3,y+3), outline=color, width=2)
    panel.paste(image.crop((110, 80, 530, 410)), (420*i, 0))
    draw.text((420*i+10, 337), f"{label.capitalize()} view · {side} arm", font=font)
    draw.text((420*i+10, 363), f"Model {item['observed']:+.2f}    Reference {item['reference']:+.2f}", font=font)
panel.save(here.parents[3] / 'site/10/wrist-track/same-pose-camera-change.png')
