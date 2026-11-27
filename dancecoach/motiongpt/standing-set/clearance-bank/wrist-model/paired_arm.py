"""Fit a 3D arm residual in a dancer-relative frame from two calibrated RGB views."""
import json
import sys
from functools import lru_cache

import numpy as np
from correct import bank, here, read

sys.path.insert(0, str(bank.parents[1]/'ensemble-pilot'))
from triangulation import triangulate


@lru_cache(None)
def observations(folder):
    poses = {r['case']: r['poses'] for r in read(folder/'vitpose-native.json')['rows']}
    return {(r['clip'], r['view'], r['tick']): poses[k] for k,r in read(folder/'images.json').items()}


@lru_cache(None)
def cameras(folder, clip):
    return {(s['view'],s['tick']): (np.array(s['K']), np.array(s['world_to_camera_cv']))
            for s in read(folder/clip/'capture/scene.json')['shots']}


def sample(folder, clip, tick, side, lag=0):
    lookup = observations(folder)
    views = [('front',tick), ('orbit',tick-lag)]
    people = [lookup[clip,view,t] for view,t in views]
    matrices = [k @ e[:3] for k,e in (cameras(folder,clip)[v,t] for v,t in views)]
    return paired_sample(people, matrices, side)


def paired_sample(people_by_view, matrices, side):
    ids = np.array([5,6,11,12,7+side,9+side])
    pixels = []
    for people in people_by_view:
        if len(people)!=1 or np.min(np.asarray(people[0]['scores'])[ids])<.2:
            return None
        pixels.append(np.array(people[0]['points'])[ids])
    positions = [triangulate(zip(matrices, pair)) for pair in zip(*pixels)]
    if any(p is None for p in positions):
        return None
    left,right,lh,rh,elbow,wrist = positions
    shoulder = positions[side]
    lateral = left-right
    scale = np.linalg.norm(lateral)
    if scale<1e-4:
        return None
    lateral /= scale
    up = (left+right-lh-rh)/2
    forward = np.cross(lateral,up)
    if np.linalg.norm(forward)<1e-4:
        return None
    forward /= np.linalg.norm(forward)
    basis = np.column_stack((lateral,np.cross(forward,lateral),forward))
    arm = np.stack([shoulder,elbow,wrist])
    vectors = np.vstack([up, np.diff(arm, axis=0)]) @ basis / scale
    return np.r_[1.,vectors.ravel()], arm, basis, scale


def fit():
    splits = read(here/'expanded/fit.json')['splits']
    groups = [[],[]]
    for folder in (bank,bank/'raise-training-expansion'):
        for clip in sorted({clip for clip,_,_ in observations(folder) if splits.get(clip)=='train'}):
            with np.load(folder/clip/'capture/mesh.npz') as mesh:
                world = mesh['xyz'][:,0]
            for tick in sorted(t for c,v,t in observations(folder) if c==clip and v=='front'):
                for side in (0,1):
                    result = sample(folder,clip,tick,side)
                    if result is None:
                        continue
                    x, arm, basis, scale = result
                    target = world[tick,np.array([16,18,20])+side]
                    groups[side].append((x, ((target-arm) @ basis/scale).ravel()))
    weights = []
    for group in groups:
        x,y = map(np.array,zip(*group))
        weights.append(np.linalg.solve(x.T@x + np.eye(x.shape[1]),x.T@y))
    np.savez(here/'paired-arm.npz',weights=weights,counts=list(map(len,groups)))


def predict(result, weights, side):
    x, arm, basis, scale = result
    return arm + scale*(x@weights[side]).reshape(3,3)@basis.T


def evaluate():
    weights = np.load(here/'paired-arm.npz')['weights']
    evidence = bank.parents[2]/'evidence/page9/stereo-wrist'
    reserve = bank/'reserved-raises'
    folders = {p.name:p for p in (bank,reserve,reserve/'original-rig',reserve/'timing',reserve/'descent',
                                   bank/'body-transfer',bank/'body-fov')}
    summary = {}
    rows = []
    for trial in ('validation','reserved','body-fov','transition-lag-0','transition-lag-4'):
        errors = []
        baseline = read(evidence/f'rgb-reach-size-check-{trial}.json')['rows']
        for row in baseline:
            if row['rgb']['reach_percent'] is None:
                continue
            folder = folders[row['layout']]
            clip,tick = row['clip'],row['tick']
            side = int(row['side']=='right')
            result = sample(folder,clip,tick,side,4 if trial.endswith('lag-4') else 0)
            if result is None:
                continue
            _,extrinsic = cameras(folder,clip)['front',tick]
            metrics = []
            learned = predict(result,weights,side)
            # Separate arm shape from global translation by anchoring the corrected chain at the RGB wrist.
            anchored = learned + (result[1][-1] - learned[-1])
            for arm in (result[1], learned, anchored):
                depth = 100*(extrinsic @ np.r_[arm[-1],1.])[2]
                reach = 100*np.linalg.norm(arm[-1]-arm[0])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
                metrics.append([depth,reach])
            methods = [[row['rgb'][k] for k in ('depth_cm','reach_percent')],*metrics]
            truth = [row['reference'][k] for k in ('depth_cm','reach_percent')]
            errors.append(abs(np.array(methods)-truth))
            rows.append(dict(trial=trial,clip=clip,layout=folder.name,tick=tick,side=row['side'],
                             depth_cm_and_reach_percent=methods,reference=truth))
        summary[trial] = dict(total=len(baseline),browser_available=sum(r['rgb']['reach_percent'] is not None for r in baseline),
                              matched=len(errors),median_errors=np.median(errors,axis=0).tolist(),
                              both_within_ten=(np.array(errors)<=10).all(axis=2).sum(axis=0).tolist())
    (here/'paired-arm-evaluation.json').write_text(json.dumps(dict(methods=['browser','triangulation','learned','wrist_anchored'],
                                                        summary=summary,rows=rows),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        fit()
    elif sys.argv[1:]==['evaluate']:
        evaluate()
    else:
        raise SystemExit('Choose fit or evaluate.')
