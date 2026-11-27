"""Select wrist offsets on successful two-camera recovery of raised wrists."""
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from correct import bank, basis, read, reserved


def observations(folder, clips):
    predictions = read(folder/'vitpose-predictions.json')['rows']
    keys = {(item['clip'],item['tick'],item['view']):key for key,item in read(folder/'images.json').items()}
    rows = []
    for clip in clips:
        capture = folder/clip/'capture'
        with np.load(capture/'mesh.npz') as data:
            joints = data['xyz'][:,0]
        cams = {(s['tick'],s['view']): np.array(s['K']) @ np.array(s['world_to_camera_cv'])[:3]
                for s in read(capture/'scene.json')['shots']}
        for tick, pose3d in enumerate(joints):
            for offset,side in enumerate(('left','right')):
                actual = pose3d[20+offset]
                if actual[2] <= pose3d[16+offset,2]:
                    continue
                matrices, pixels, features = [], [], []
                for view in ('front','orbit'):
                    people = predictions[keys[clip,tick,view]]
                    pose = people[0] if len(people)==1 else {}
                    matrices.append(cams[tick,view])
                    pixels.append(pose.get(side+'_wrist',[np.nan,np.nan]))
                    arm = basis(pose,side)
                    features.append(np.zeros((2,3)) if arm is None else arm)
                rows.append((clip, matrices,pixels,features, actual))
    return rows


def evaluate(rows, w):
    clips, matrices, pixels, features, targets = map(np.array, zip(*rows))
    uv = pixels + features @ w
    valid = np.isfinite(uv).all(axis=(1,2))
    equations = np.nan_to_num(uv)[...,None]*matrices[:,:,2:3,:] - matrices[:,:,:2,:]
    _, _, vectors = np.linalg.svd(equations.reshape(-1,4,4))
    h = vectors[:,-1]
    with np.errstate(divide='ignore',invalid='ignore'):
        h = h/h[:,3:]
        projected = (matrices @ h[:,None,:,None])[...,0]
        residual = np.linalg.norm(projected[:,:,:2]/projected[:,:,2:]-uv,axis=2).max(axis=1)
    error = np.linalg.norm(targets-h[:,:3],axis=1)
    accept = valid & (projected[:,:,2]>0).all(axis=1) & (residual<=3)
    success = accept & (error<=.1)
    return {clip:dict(total=int(mask.sum()), passed=int(success[mask].sum()),
                      inaccurate_accepted=int((accept & ~success)[mask].sum()))
            for clip in np.unique(clips) if (mask := clips==clip).any()}


def ranking(scores, weights):
    # Give each performance/build equal weight regardless of hold duration.
    return (np.mean([r['passed']/r['total'] for r in scores.values()]),
            -np.mean([r['inaccurate_accepted']/r['total'] for r in scores.values()]),
            -np.linalg.norm(weights))


inventory = read(bank/'inventory.json')
def clips(split):
    return [f"clearance-{r['seed']}" for r in inventory if r['split']==split and not r['duplicate_of']]

expansion = bank/'raise-training-expansion'
training = observations(bank, clips('train')) + observations(expansion,[r['clip'] for r in read(expansion/'verification.json')])
grid = [np.array(w) for w in product((-.12,-.06,0.,.06,.12),repeat=3)]
trained = max(grid,key=lambda w:ranking(evaluate(training,w),w))
candidates = dict(original=np.zeros(3), image_selected=np.load(here.parent/'expanded/weights.npz')['weights'], stereo_trained=trained)
validation = observations(bank,clips('validation'))
scores = {name:evaluate(validation,w) for name,w in candidates.items()}
selected = max(candidates,key=lambda name:ranking(scores[name],candidates[name]))
w = candidates[selected]
decision = dict(selected=selected,weights=w.tolist(),candidate_weights={n:v.tolist() for n,v in candidates.items()},
                validation=scores, training=evaluate(training,w))
(here/'selection.json').write_text(json.dumps(decision,indent=2)+'\n')
np.savez(here/'weights.npz',weights=w)
for name, folder in [('original',reserved/'original-rig'),('rotated',reserved)]:
    data = read(folder/'vitpose-predictions.json')
    for people in data['rows'].values():
        for pose in people:
            for side in ('left','right'):
                x = basis(pose,side)
                if x is not None:
                    landmark = side+'_wrist'
                    pose[landmark]=(pose[landmark]+x@w).tolist()
    (here/(name+'.json')).write_text(json.dumps(data)+'\n')
body = bank/'body-transfer'
test = observations(bank,clips('test')) + observations(body, sorted({r['clip'] for r in read(body/'images.json').values()}))
transfer = {name:evaluate(test,candidates[name]) for name in {'original',selected}}
(here/'body-scores.json').write_text(json.dumps(transfer,indent=2)+'\n')
print(selected,scores,transfer)
