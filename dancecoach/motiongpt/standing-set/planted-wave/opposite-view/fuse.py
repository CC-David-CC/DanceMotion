"""Evaluate three-view inlier selection, with predictions saved before scoring."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'clearance-bank/wrist-model'))
from paired_arm import bank, read, triangulate
import wave_views as wave

camera = read(out/'camera.json')
opposite = {r['tick']:r['poses'] for r in read(out/'predictions.json')['rows']}
mat = np.diag([1,-1,-1,1]) @ camera['world_to_camera']
matrices = [*wave.matrices, np.asarray(wave.ks[1]) @ mat[:3]]
names = ['front','oblique','opposite']


def hypotheses(observations):
    visible = [i for i,p in enumerate(observations) if p is not None]
    options = []
    for n in (2,3):
        for group in combinations(visible,n):
            xyz = triangulate([(matrices[i],observations[i]) for i in group])
            if xyz is None:
                continue
            errors = {}
            for i in visible:
                p = matrices[i] @ np.r_[xyz,1]
                errors[i] = float(np.linalg.norm(p[:2]/p[2]-observations[i])) if p[2]>0 else float('inf')
            if max(errors[i] for i in group)>5:
                continue
            # Prefer more agreeing cameras, then less total error after clipping each residual at 5 px.
            support = sum(e<=5 for e in errors.values())
            loss = sum(min(e,5)**2 for e in errors.values())
            options.append(((-support,loss,-len(group)),dict(xyz=xyz.tolist(),used=[names[i] for i in group],support=support)))
    return min(options,key=lambda h:h[0])[1] if options else None


def decode(joints, minimum):
    points = [np.asarray(j['xyz']) if j and j['support']>=minimum else None for j in joints]
    wrist = points[2]
    depth = float(100*(wave.extrinsics[0]@np.r_[wrist,1])[2]) if wrist is not None else None
    reach = None
    if all(p is not None for p in points):
        lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
        if min(lengths)>=.001:
            reach = float(100*np.linalg.norm(wrist-points[0])/sum(lengths))
    return dict(depth=depth,reach=reach)


def observe():
    rows = []
    for t in camera['ticks']:
        poses = [wave.poses['front',t],wave.poses['oblique',t],opposite[t]]
        joints = []
        pairs = {group:[] for group in combinations(range(3),2)}
        for j in (6,8,10):
            obs = [np.asarray(p[0]['points'][j]) if len(p)==1 and p[0]['scores'][j]>=.2 else None for p in poses]
            obs = [v if v is not None and np.all((0<=v)&(v<=320)) else None for v in obs]
            joints.append(hypotheses(obs))
            for group,results in pairs.items():
                results.append(hypotheses([v if i in group else None for i,v in enumerate(obs)]))
        controls = {'+'.join(names[i] for i in group):decode(results,2) for group,results in pairs.items()}
        rows.append(dict(tick=t,joints=joints,**controls,any_pair=decode(joints,2),three_agree=decode(joints,3)))
    (out/'fusion-frozen.json').write_text(json.dumps(rows)+'\n')


def score():
    rows = read(out/'fusion-frozen.json')
    baseline = read(out/'results.json')['rows']
    summary = {}
    for method in ('oblique','opposite','front+oblique','front+opposite','oblique+opposite','any_pair','three_agree'):
        counts = dict(frames=len(rows),depths=0,depth_within_10cm=0,arms=0,both_within_ten=0)
        for i,row in enumerate(rows):
            ref = baseline['oblique'][i]
            assert row['tick']==ref['tick']==baseline['opposite'][i]['tick']
            v = baseline[method][i] if method in baseline else row[method]
            if v['depth'] is None:
                continue
            good_depth = abs(v['depth']-ref['reference'][0])<=10
            counts['depths']+=1
            counts['depth_within_10cm']+=good_depth
            if v['reach'] is not None:
                counts['arms']+=1
                counts['both_within_ten']+=good_depth and abs(v['reach']-ref['reference'][1])<=10
        summary[method]=counts
    (out/'fusion-scores.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    observe()
    score()
