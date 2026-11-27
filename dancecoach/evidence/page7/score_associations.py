"""Compare frozen tracks with both pelvis projections after inference."""
import hashlib
import json
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[2]
score = json.loads((folder/'rgb-full-score.json').read_text())
predictions = (folder/'rgb-full-predictions.json').read_bytes()
assert hashlib.sha256(predictions).hexdigest() == score['prediction_sha256']
rows = []
for camera, sequence in json.loads(predictions).items():
    for frame, predicted in zip(score['frames'], sequence, strict=True):
        step = 59 if camera == 'room_SE' else (60 if frame in (701,749,797) else 61)
        evidence = root/f'data/occlusion_step{step}/evidence_{frame:06}.json'
        views = json.loads(evidence.read_text())['views']
        view = next(v for v in views.values() if v['camera_id'] == camera)
        by_person = {q['person_id']: q['original_projection']['pixel_xy']
                     for q in view['joint_queries'] if q['joint'] == 'pelvis'}
        truth = np.array([by_person[p] for p in score['person_order']])
        distances = np.linalg.norm(np.asarray(predicted)[:,None,:]-truth[None,:,:], axis=2)
        rows.append(dict(camera=camera,frame=frame,distances_px=distances.round(3).tolist(),
                         separation_px=round(float(np.linalg.norm(truth[0]-truth[1])),3),
                         nearest_reference=distances.argmin(axis=1).tolist()))
report=dict(rows=rows,person_order=score['person_order'],prediction_sha256=score['prediction_sha256'],
            method='Rows of each distance matrix are predicted tracks; columns are reference dancers. Nearest reference is a geometric diagnostic.')
(folder/'rgb-association-score.json').write_text(json.dumps(report,indent=2)+'\n')
for camera in ('room_SE','camera_occlusion_001'):
    sub=[r for r in rows if r['camera']==camera]
    print(camera,sub[-1],[(r['frame'],r['nearest_reference']) for r in sub if r['nearest_reference']!=[0,1]])
