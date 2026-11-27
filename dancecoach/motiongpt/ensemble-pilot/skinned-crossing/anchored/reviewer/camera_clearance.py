"""Evaluate frozen poses using identical simulated reviewer taps across camera pairs."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
here = Path(__file__).resolve().parent
views = ('front', 'diagonal', 'moving')
pairs = list(combinations(views, 2))
setups = {'front': (root, 'front'), 'diagonal': (root/'placement','orbit'), 'moving': (root,'orbit')}
import sys
sys.path.insert(0, str(here.parents[4]))
from reference_api import shoulder_level_reading


def read(path):
    return json.loads(path.read_text())


def arm_observation(people, tap, side):
    matches = [p for p in people if np.linalg.norm(np.mean(np.array(p['points'])[[11,12]],axis=0)-tap)<=15]
    if len(matches)!=1:
        return None
    p = matches[0]
    idx = [5,7,9] if side=='left' else [6,8,10]
    xy = np.array(p['points'])[idx]
    if min(p['scores'][i] for i in [*idx,11,12])<.2 or not ((xy>=0)&(xy<[640,480])).all():
        return None
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if min(lengths)<2:
        return None
    return xy,round(float((xy[0,1]-xy[2,1])/lengths.sum()),3)


def world_reading(cameras, points):
    xyz=[]
    for observations in zip(*points):
        rows=[]
        for camera,(u,v) in zip(cameras,observations):
            rows.extend((u*camera[2]-camera[0],v*camera[2]-camera[1]))
        h=np.linalg.svd(rows)[2][-1]
        if abs(h[3])<1e-9:
            return None
        h=h/h[3]
        for camera,xy in zip(cameras,observations):
            q=camera@h
            if q[2]<=0 or np.linalg.norm(q[:2]/q[2]-xy)>3:
                return None
        xyz.append(h[:3])
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if min(lengths)<1e-6:
        return None
    height=(xyz[2][2]-xyz[0][2])/lengths.sum()
    return None if abs(height)<.1 else bool(height>0)


def assess(records, field, truth):
    counts=Counter()
    for r in records:
        value=r[field]
        if value is None:
            counts['withheld']+=1
        elif value:
            counts['true_above' if r[truth] is True else 'false_above']+=1
        else:
            counts['true_below' if r[truth] is False else 'false_below']+=1
    return counts


def run(case):
    inputs={}
    model_hashes=[]
    for view,(folder,label) in setups.items():
        dataset=read(folder/'carry/predictions.json')
        model_hashes.append(dataset['model_hashes'])
        poses={r['tick']:r['poses'] for r in dataset['rows'] if r['case']==case and r['view']==label}
        cams={s['tick']:np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in read(folder/case/'scene.json')['shots'] if s['view']==label}
        inputs[view]=(poses,cams,np.load(folder/case/(label+'-targets.npy')))
    assert all(m==model_hashes[0] for m in model_hashes)
    xyz=np.load(root/case/'mesh.npz')['xyz']
    results=[]
    positive_errors={v:[] for v in views}
    opposite_closer=Counter()
    for tick,people in enumerate(xyz):
        for person,joints in enumerate(people):
            for side,(shoulder,wrist) in {'left':(16,20),'right':(17,21)}.items():
                obs={}
                truth={}
                for view,(poses,cams,uv) in inputs.items():
                    target=uv[tick,person]
                    obs[view]=arm_observation(poses[tick],target[[1,2]].mean(axis=0),side)
                    truth[view]=bool(target[wrist,1]<target[shoulder,1])
                if truth['front'] and truth['diagonal']:
                    for view in views:
                        if obs[view] is None:
                            continue
                        target=inputs[view][2][tick,person,[shoulder,shoulder+2,wrist]]
                        opposite=1 if side=='left' else -1
                        other=inputs[view][2][tick,person,[shoulder+opposite,shoulder+2+opposite,wrist+opposite]]
                        if np.linalg.norm(obs[view][0]-other,axis=1).mean()<np.linalg.norm(obs[view][0]-target,axis=1).mean():
                            opposite_closer[view]+=1
                        positive_errors[view].append(np.linalg.norm(obs[view][0]-target,axis=1))
                for pair in pairs:
                    values=[obs[v] for v in pair if obs[v] is not None]
                    reading=shoulder_level_reading([a[1] for a in values])
                    classification={'above in both images':True,'below in both images':False}.get(reading)
                    world=world_reading([inputs[v][1][tick] for v in pair],[a[0] for a in values]) if len(values)==2 else None
                    results.append(dict(tick=tick,person=person,side=side,pair='+'.join(pair),
                        original_positive=truth['front'] and truth['diagonal'],projected=classification,
                        projected_truth=truth[pair[0]] if truth[pair[0]]==truth[pair[1]] else None,
                        world=world,world_truth=bool(joints[wrist,2]>joints[shoulder,2])))
    summary={}
    for pair in pairs:
        name='+'.join(pair)
        rows=[r for r in results if r['pair']==name]
        summary[name]=dict(projected=assess(rows,'projected','projected_truth'),world=assess(rows,'world','world_truth'),
                           original_positives=assess([r for r in rows if r['original_positive']],'world','world_truth'))
    errors={v:dict(count=len(rows),closer_to_opposite_arm=opposite_closer[v],median_shoulder_elbow_wrist_px=np.median(rows,axis=0).tolist() if rows else []) for v,rows in positive_errors.items()}
    return dict(summary=summary,rows=results,model=model_hashes[0],original_positive_errors=errors)


if __name__=='__main__':
    report={case:run(case) for case in ('stand','wave')}
    (here/'camera-clearance.json').write_text(json.dumps(report)+'\n')
    for case,data in report.items():
        print(case,data['summary'],data['original_positive_errors'])
