"""Evaluate the frozen two-model agreement rule on the moving wrist in each trial."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
project = here.parents[2]
bundle = project/'evidence/page10/gap-wrist/angle/orbit/wrist-heatmap/mixed/agreement/bundle'
sys.path.insert(0,str(bundle))
from pair_views import intersect

folder = here/'arm-heatmap-transfer'
background = "--gray-background" in sys.argv
mesh = next((arg for arg in sys.argv[1:] if arg in ('mesh-black','mesh-gray')),None)
if mesh:
    folder = folder/mesh
if background:
    folder = folder/"gray-background"
wave, = (here/'composed-half-speed').glob('*body1.1*')
raise_trial = here.parent/'held-out-raises/raise-left/standing-controller-50hz-d450-world-arms2x'
report = {}
for case, trial, capture, wrist in [('wave',wave,wave/'blender-views',21),('raise',raise_trial,here/'raise-low-transfer',20)]:
    if mesh and case != 'wave':
        continue
    cal = json.loads((capture/'calibration-and-joints.json').read_text())
    cameras, means, disagreements = [], [], []
    views = {}
    for view, c in cal['views'].items():
        m = np.array(c['projection']) @ np.array(c['world_to_camera'])
        cameras.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
        truth = np.array(c['pixels'])[:,wrist]
        errors = {}
        with np.load(folder/f'pred-{case}-{view}.npz') as p:
            assert p['input_sha256']==hashlib.sha256((folder/f'rgb-{case}-{view}.npz').read_bytes()).hexdigest()
            predictions = []
            for branch in ['waves','mixed']:
                assert p[branch+'_sha256']==hashlib.sha256((bundle/(branch+'.pt')).read_bytes()).hexdigest()
                uv = p[branch][:,wrist-16]
                err = np.linalg.norm(uv-truth,axis=1)
                predictions.append(uv)
                errors[branch] = dict(median_px=float(np.median(err)),within_5px=int(np.sum(err<=5)))
        views[view] = errors
        means.append(np.mean(predictions,axis=0))
        disagreements.append(np.linalg.norm(predictions[0]-predictions[1],axis=1))
    with np.load(trial/'motion.npz') as a:
        xyz = a['positions_y_up'][:,wrist,[0,2,1]].copy()
        xyz[:,1]*=-1
        np.testing.assert_array_equal(a['time_s'],cal['time_s'])
    errors = []
    for t in np.flatnonzero(np.max(disagreements,axis=0)<=4):
        pred = intersect(cameras,[uv[t] for uv in means])
        if pred is not None:
            errors.append(100*np.linalg.norm(pred-xyz[t]))
    report[case] = dict(frames=len(xyz),side='right' if wrist==21 else 'left',views=views,
                        stereo_accepted=len(errors),within_10cm=int(np.sum(np.array(errors)<=10)),
                        median_cm=float(np.median(errors)) if errors else None)
print(json.dumps(report))
suffix = '-'+mesh if mesh else '-gray' if background else ''
(project/'site/6'/f'composed-wave-arm-heatmaps{suffix}.json').write_text(json.dumps(report,indent=2)+'\n')
