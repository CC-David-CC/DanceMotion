"""Evaluate synthetic camera contributions by replacing one detected wrist at a time."""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'observer/single_view'))
from triangulate import reconstruct

for wave in (420, 451, 453):
    folder = root/f'dataset/wave-{wave}-dropouts'
    trial = root/f'motiongpt/standing-set/candidates/right-wave-261125{wave}/standing-controller-50hz-d450'
    cameras = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
    rows = json.loads((folder/'vitpose-full-frame-native.json').read_text())['rows']
    with np.load(folder/'wrist-reporting-decisions.npz') as decisions:
        frames = decisions['frame'][decisions['accepted']]
    with np.load(trial/'motion.npz') as motion:
        target = motion['positions_y_up'][frames,21][:,[0,2,1]]*[1,-1,1]
    detected, exact = {}, {}
    for view in ('front','oblique'):
        detected[view] = np.array([r['poses'][0]['points'][10] for r in rows if r['view']==view])[frames]
        exact[view] = np.asarray(cameras[view]['pixels'])[frames,21]
    report = {}
    for label in ('original','front','oblique','both'):
        points = {v: exact[v] if label in (v,'both') else detected[v] for v in detected}
        difference = 100*np.linalg.norm(reconstruct(points,cameras)-target,axis=1)
        report[label] = dict(within_5cm=int((difference<=5).sum()),total=len(frames),
                             median_cm=float(np.median(difference)),max_cm=float(difference.max()))
        if label=='both':
            assert difference.max()<.001
    (folder/'wrist-camera-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(wave,{k:v['within_5cm'] for k,v in report.items()})
