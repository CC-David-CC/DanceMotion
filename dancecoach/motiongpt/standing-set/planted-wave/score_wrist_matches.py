"""Compare both frozen right-wrist assignments against the realized trajectory."""
import hashlib
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
folder = here/'composed-half-speed'
file = folder/'matched-wrists.npz'
with np.load(next(folder.glob('*body1.1*/motion.npz'))) as motion:
    truth = motion['positions_y_up'][:,21,[0,2,1]].copy()
    truth[:,1] *= -1
    times = motion['time_s']
with np.load(file) as result:
    before,after = [100*np.linalg.norm(result[k]-truth,axis=1) for k in ('original','right')]
    swap = result['swap']
    rows = {}
    for label,values,mask in [('original',before,'valid'),('matched',after,'valid'),
                              ('original_filtered',before,'original_consistent'),('matched_filtered',after,'consistent')]:
        subset = values[result[mask]]
        rows[label] = dict(frames=len(subset), within_10cm=int(sum(subset<=10)), median_cm=float(np.median(subset)),
                           p95_cm=float(np.percentile(subset,95)))
    report = dict(samples=len(times),eligible=int(result['eligible'].sum()),swapped=int(swap.sum()),
                  improved=int(np.sum(swap & (after<before))),worsened=int(np.sum(swap & (after>before))),
                  gained_within_10cm=int(np.sum(swap & (after<=10) & (before>10))),
                  lost_within_10cm=int(np.sum(swap & (before<=10) & (after>10))),
                  results=rows, prediction_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  method='Anchor side labels to front. For four confident detections choose the oblique assignment with smaller sum of squared reprojection errors. Filtered estimates additionally require at most 3 pixels of right-wrist reprojection error in each view.')
# Evaluator-only diagnostic: is either confident oblique wrist close enough?
cal = json.loads(next(folder.glob('*body1.1*/blender-views/calibration-and-joints.json')).read_text())
labels = np.array(cal['views']['oblique']['pixels'])[:,21]
stream = [r for r in json.loads((folder/'vitpose-native.json').read_text())['rows'] if r['view']=='oblique']
pred = np.array([r['poses'][0]['points'][9:11] for r in stream])
conf = np.array([r['poses'][0]['scores'][9:11] for r in stream])
distance = np.linalg.norm(pred-labels[:,None,:],axis=-1)
near = (distance<=5) & (conf>=.2)
report['oblique_candidate_availability_at_5px'] = dict(right_candidate=int(near[:,1].sum()),
    only_left_candidate=int((near[:,0] & ~near[:,1]).sum()), neither_candidate=int((~near.any(axis=1)).sum()))
print(json.dumps(report))
(here.parents[2]/'site/6/composed-wave-wrist-matching.json').write_text(json.dumps(report,indent=2)+'\n')
