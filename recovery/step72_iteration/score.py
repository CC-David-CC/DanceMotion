"""Score existing frozen predictions without executing held-out inference again."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
dataset = json.loads((root / 'dataset.json').read_text())
rows = {r['sample_id']: r for r in dataset['rows'] if r['role'] == 'reserved'}
assert len(rows) == 160
output = csv.writer(sys.stdout)
output.writerow(['model','performance','camera','height_band_px','anatomy','joints','mean_px','p95_px','mean_fraction_height','p95_fraction_height'])
for model in ('source','narrow','broad'):
    path = root / 'results/evaluation' / (model + '_predictions.json')
    groups = defaultdict(list)
    seen = set()
    for prediction in json.loads(path.read_text())['rows']:
        if prediction['role'] != 'reserved':
            continue
        key = prediction['sample_id']
        assert key not in seen
        seen.add(key)
        row = rows[key]
        truth = np.asarray(row['pixel_xy'])
        height = np.ptp(truth[:,1])
        band = '<160' if height < 160 else '160-219' if height < 220 else '220+'
        errors = np.linalg.norm(np.asarray(prediction['pixel_xy']) - truth, axis=1)
        for joint, error in zip(dataset['joint_names'], errors, strict=True):
            anatomy = joint.split('_')[-1]
            for group in ['all'] + ([anatomy] if anatomy in ('ankle','hindfoot','toe') else []):
                for case in ('all',row['case_id']):
                    for camera in ('all',row['camera_id']):
                        for size in ('all',band):
                            groups[case,camera,size,group].append((error,error/height))
    assert seen == rows.keys()
    for keys, values in sorted(groups.items()):
        px, relative = np.asarray(values).T
        output.writerow([model,*keys,len(values),px.mean(),np.percentile(px,95),relative.mean(),np.percentile(relative,95)])
