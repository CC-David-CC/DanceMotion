"""Compare an image-height mean with a regularized body-normalized two-view regression."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np

here=Path(__file__).resolve().parent
def read(name):
    return json.loads((here/name).read_text())
ids=read('images.json')
prefix='vitpose-' if '--vitpose' in sys.argv else ''
inference=read('vitpose-predictions.json' if prefix else 'crop-predictions.json')
poses={(ids[k]['clip'],ids[k]['tick'],ids[k]['view']):p for k,p in inference['rows'].items()}
jobs=[r for r in read('inventory.json') if r['duplicate_of'] is None]
assert len(jobs)==len({r['native_positions_sha256'] for r in jobs})
sides=['left','right']

def features(clip,tick,side):
    x=[1.]
    for v in ['front','orbit']:
        people=poses[clip,tick,v]
        if len(people)!=1:
            return None
        points=people[0]
        names=[side+'_'+n for n in ['shoulder','elbow','wrist']]
        if not all(n in points for n in names):
            return None
        arm=np.array([points[n] for n in names])
        lengths=np.linalg.norm(np.diff(arm,axis=0),axis=1)
        if min(lengths)<2:
            return None
        x.extend((arm[0,1]-arm[1:,1])/sum(lengths))
    return np.array(x)

def labels(clip):
    with np.load(here/clip/'capture/mesh.npz') as f:
        joints=f['xyz'][:,0]
    arms=joints[:,[16,18,20,17,19,21]].reshape(-1,2,3,3)
    return (arms[:,:,2,2]-arms[:,:,0,2])/np.linalg.norm(np.diff(arms,axis=2),axis=3).sum(axis=2)

X=[];Y=[]
for job in jobs:
    if job['split']!='train':
        continue
    clip=f"clearance-{job['seed']}"
    for t,target in enumerate(labels(clip)):
        for i,side in enumerate(sides):
            x=features(clip,t,side)
            if x is not None:
                X.append(x);Y.append(target[i])
if not X:
    raise ValueError('No valid two-view training wrists')
X=np.array(X)
prior=np.array([0.,0.,.5,0.,.5])
w=prior+np.linalg.solve(X.T@X+np.eye(5),X.T@(Y-X@prior))
np.savez(here/(prefix+'fusion.npz'),weights=w,observation_count=len(X),source_hashes=[j['native_positions_sha256'] for j in jobs if j['split']=='train'])
# Freeze per-frame answers for both methods before opening reserved labels.
rows=[]
for job in jobs:
    clip=f"clearance-{job['seed']}"
    for t in range(12):
        for side in sides:
            x=features(clip,t,side)
            rows.append(dict(clip=clip,tick=t,split=job['split'],side=side,
                             mean=None if x is None else float(x@prior),
                             learned=None if x is None else float(x@w)))
(here/(prefix+'fusion-frozen.json')).write_text(json.dumps(rows))
truth={r['clip']:labels(r['clip']) for r in rows if r['tick']==0 and r['side']=='left'}
for r in rows:
    r['height']=float(truth[r['clip']][r['tick'],sides.index(r['side'])])
scores={}
for split in ['train','validation','test']:
    scores[split]={}
    for method in ['mean','learned']:
        counts=Counter()
        errors=[]
        for r in rows:
            if r['split']!=split:
                continue
            value=r[method]
            above=r['height']>0
            counts['actual_above']+=above
            if value is None or abs(value)<.1:
                counts['withheld']+=1
            else:
                counts[('correct_' if (value>0)==above else 'wrong_')+('above' if value>0 else 'below')]+=1
            if value is not None:
                errors.append(abs(value-r['height']))
        scores[split][method]=dict(counts,mean_absolute_error=float(np.mean(errors)) if errors else None)
(here/(prefix+'fusion-scores.json')).write_text(json.dumps(dict(scores=scores,records=rows),indent=2))
print(len(X),scores)
