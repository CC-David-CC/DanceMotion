"""Test torso patch appearance against competing fresh pose proposals during detector gaps."""
import hashlib
import json
from collections import Counter

import cv2
import numpy as np

from freeze import here, read, root, torsos
from reference_assignment import reference_assignment

out = here/'hold1s'
scene = {'travel': 'travel-scenes/travel-two', 'orbit': 'crossing-scenes/orbit-two'}
joints = [5, 6, 11, 12]
weights = np.float32([[(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
                      for v in np.linspace(.15, .85, 8) for u in np.linspace(.15, .85, 8)])


def key(row):
    return row['case'], row['view'], row['tick']


def predictions(directory):
    data = read(directory/'predictions.json')
    assert hashlib.sha256((directory/'boxes.json').read_bytes()).hexdigest() == data['manifest_sha256']
    return {key(row): row for row in data['rows']}


def signature(image, pose):
    if np.min(np.asarray(pose['scores'])[joints]) < .2:
        return None
    corners = np.float32(pose['points'])[joints]
    area = cv2.contourArea(corners[[0, 1, 3, 2]])
    if area < 25:
        return None
    grid = (weights @ corners).reshape(8, 8, 2)
    return cv2.remap(image, grid, None, cv2.INTER_LINEAR)


def trial():
    fresh = predictions(here)
    alternate = predictions(here.parent)
    hashes = {key(row): row['sha256'] for row in read(here/'boxes.json')}

    def pixels(case, view, tick):
        path = root/scene[case]/'blender-shared'/view/f'{tick:04}.png'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[case,view,tick]
        return cv2.cvtColor(cv2.imread(str(path)).astype(np.float32)/255, cv2.COLOR_BGR2Lab)

    rows = []
    for item in read(out/'boxes.json'):
        case, view, tick = key(item)
        donor = item['donor_tick']
        anchor, = fresh[case,view,donor]['poses']
        template = signature(pixels(case,view,donor), anchor)
        current = pixels(case,view,tick)
        poses = alternate[key(item)]['poses']
        scores = []
        for index, pose in enumerate(poses):
            candidate = signature(current, pose)
            if candidate is not None and template is not None:
                distance = float(np.median(np.linalg.norm(candidate-template,axis=2)))
                scores.append((distance, index))
        scores.sort()
        selected = None
        if len(scores) >= 2 and scores[0][0] <= 10 and scores[1][0]-scores[0][0] >= 5:
            selected = scores[0][1]
        rows.append(dict(case=case, view=view, tick=tick, donor_tick=donor,
                         candidates=len(poses), scores=scores, selected=selected))
    return rows


def evaluate(rows):
    fresh = predictions(here)
    alternate = predictions(here.parent)
    evaluated = []
    for row in rows:
        case, view, tick = key(row)
        cap = root/scene[case]/'blender-shared'
        names = read(cap/'report.json')['joints']
        donor = row['donor_tick']
        with np.load(cap/(view+'.npz')) as archive:
            uv = archive['uv_px'][[donor,tick]]
        source = reference_assignment(torsos(fresh[case,view,donor]), uv[0], names)[0].get(0)
        matches = reference_assignment(torsos(alternate[key(row)]), uv[1], names)[0]
        target = matches.get(row['selected'])
        outcome = 'withheld'
        if row['selected'] is not None:
            outcome = 'unresolved' if None in (source,target) else 'same' if source == target else 'switched'
        ranked = matches.get(row['scores'][0][1]) if len(row['scores']) >= 2 else None
        evaluated.append(dict(row, nearest_competing_id=ranked, source_id=source, selected_id=target, outcome=outcome,
                              both_reference_dancers_recovered=len(matches)==2))
    return evaluated


if __name__ == '__main__':
    frozen = out/'appearance-decisions.json'
    frozen.write_text(json.dumps(trial(), indent=2)+'\n')
    scored = evaluate(read(frozen))
    (out/'appearance-evaluation.json').write_text(json.dumps(scored, indent=2)+'\n')
    print(Counter(r['outcome'] for r in scored))
    print(Counter((r['both_reference_dancers_recovered'], r['outcome']) for r in scored))
