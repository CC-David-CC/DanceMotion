"""Apply the registered bilateral screen to fixed cameras and a composed wave."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
project = here.parents[2]
models = project/'evidence/page10/gap-wrist/angle/orbit/wrist-heatmap'
sys.path.insert(0,str(models/'mixed/agreement/bundle'))
from pair_views import intersect

trial, = (here/'composed-half-speed').glob('*body1.1*')
views = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
weights = dict(original=models/'mixed',original_mirror=models/'mixed/mirrored',
               varied=models/'background/mixed',varied_mirror=models/'background/mirrored')
with np.load(trial/'motion.npz') as motion:
    truth = motion['positions_y_up'][:,20:22,:][:,:,[0,2,1]].copy()
    truth[:,:,1] *= -1

report = dict(frames=len(truth),agreement_px=4,accuracy_cm=10,
              weights_sha256={key:hashlib.sha256((p/'arm-heatmaps.pt').read_bytes()).hexdigest() for key,p in weights.items()},
              conditions={})
for appearance in ('mesh-black','mesh-gray'):
    folder = here/'arm-heatmap-transfer'/appearance
    condition = {}
    for pair in ('original','varied'):
        cameras, predictions, masks = [], [], []
        for view,c in views.items():
            m = np.asarray(c['projection']) @ np.asarray(c['world_to_camera'])
            cameras.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
            with np.load(folder/'background-weights'/f'pred-wave-{view}.npz') as p:
                assert p['input_sha256']==hashlib.sha256((folder/f'rgb-wave-{view}.npz').read_bytes()).hexdigest()
                wrists = []
                for key in (pair,pair+'_mirror'):
                    assert p[key+'_sha256']==report['weights_sha256'][key]
                    wrists.append(p[key][:,4:6])
                masks.append(np.linalg.norm(wrists[0]-wrists[1],axis=2)<=4)
                predictions.append(np.mean(wrists,axis=0))
        xyz = np.full_like(truth,np.nan)
        for t,w in zip(*np.nonzero(np.logical_and.reduce(masks))):
            point = intersect(cameras,[uv[t,w] for uv in predictions])
            if point is not None:
                xyz[t,w] = point
        np.savez_compressed(folder/'background-weights'/f'{pair}-3d.npz',wrist_xyz=xyz)
        errors = 100*np.linalg.norm(xyz-truth,axis=2)
        result = {}
        for i,label in enumerate(('left','right')):
            e = errors[np.isfinite(errors[:,i]),i]
            result[label] = dict(accepted=len(e), within_10cm=int(np.sum(e<=10)),
                                 median_cm=float(np.median(e)) if len(e) else None)
        both = errors[np.isfinite(errors).all(axis=1)]
        accurate = int(np.sum(np.max(both,axis=1)<=10))
        result['bilateral'] = dict(accepted=len(both), within_10cm=accurate,
                                   screen_pass=bool(len(both)>=.25*len(truth) and accurate>=.9*len(both)))
        condition[pair] = result
    report['conditions'][appearance] = condition
print(json.dumps(report['conditions']))
(project/'site/6/composed-wave-background-weights.json').write_text(json.dumps(report,indent=2)+'\n')
