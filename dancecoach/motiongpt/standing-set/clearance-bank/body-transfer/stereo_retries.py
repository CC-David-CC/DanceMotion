"""Compare stereo and monocular peaks in the same view, and score actual world-space rise."""
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2]/'ensemble-pilot'))
from triangulation import triangulate

views = ('front','orbit')
joints = ('left_shoulder','left_elbow','left_wrist')


def read(path):
    return json.loads(path.read_text())


def project(matrix, arm):
    xyw = arm @ matrix[:,:3].T + matrix[:,3]
    return xyw[:,:2]/xyw[:,2:]


def rise(arm):
    return float((arm[0,1]-arm[2,1])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum())


def recover(folder):
    manifest = read(folder/'images.json')
    poses = read(folder/'vitpose-predictions.json')['rows']
    output = {}
    for clip in sorted({row['clip'] for row in manifest.values()}):
        capture = folder/clip/'capture'
        shots = {(s['tick'],s['view']):s for s in read(capture/'scene.json')['shots']}
        ids = {(r['tick'],r['view']):key for key,r in manifest.items() if r['clip']==clip}
        samples = []
        for tick in range(12):
            matrices, arms = [], []
            for view in views:
                shot = shots[tick,view]
                matrices.append(np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3])
                people = poses[ids[tick,view]]
                assert len(people)==1 and all(j in people[0] for j in joints)
                arms.append(np.array([people[0][j] for j in joints]))
            assert shots[tick,'front']['source_tick']==shots[tick,'orbit']['source_tick']
            world = [triangulate(list(zip(matrices, points))) for points in zip(*arms)]
            row = dict(tick=tick, source_tick=shot['source_tick'],mono=[rise(a) for a in arms])
            if all(p is not None for p in world):
                arm = np.array(world)
                projected = [project(m,arm) for m in matrices]
                row.update(world_height_cm=float(100*(arm[2,2]-arm[0,2])),
                           projected=[rise(p) for p in projected],
                           residual_px=float(max(np.linalg.norm(p-a,axis=1).max() for p,a in zip(projected,arms))))
            samples.append(row)
        output[clip]=samples
    return output


def score(folder, clip, rows, cutoff):
    capture=folder/clip/'capture'
    with np.load(capture/'mesh.npz') as data:
        world=data['xyz'][:,0]
    true_heights=100*(world[:,20,2]-world[:,16,2])
    accepted=[r for r in rows if 'residual_px' in r and (cutoff is None or r['residual_px']<=cutoff)]
    result=dict(count=len(accepted),true_peak_cm=float(max(true_heights)),accepted_ticks=[r['tick'] for r in accepted])
    peak_tick=int(np.argmax(true_heights))
    result['true_peak_tick']=peak_tick
    result['true_peak_retained']=peak_tick in result['accepted_ticks']
    if not accepted:
        return result
    result['true_peak_on_accepted_cm']=float(max(true_heights[r['tick']] for r in accepted))
    result['estimated_peak_cm']=max(r['world_height_cm'] for r in accepted)
    for index,view in enumerate(views):
        targets=np.load(capture/(view+'-targets.npy'))
        source=[rise(t[0,[16,18,20]]) for t in targets]
        result[view]=dict(stereo=max(r['projected'][index] for r in accepted),
                          mono=max(r['mono'][index] for r in accepted),
                          source=max(source),source_on_accepted=max(source[r['tick']] for r in accepted))
    return result


folders=[here,here.with_name('body-transfer-retry')]
observed=list(map(recover,folders))
assert observed[0].keys()==observed[1].keys()
# Persist decisions independently of the evaluator's access to simulated joints.
(here/'stereo-retry-observations.json').write_text(json.dumps(observed,indent=2)+'\n')
results=[]
for cutoff in (None,3):
    for clip in observed[0]:
        a,b=[score(f,clip,r[clip],cutoff) for f,r in zip(folders,observed)]
        row=dict(build=clip,residual_limit_px=cutoff,original=a,retry=b)
        if a['count'] and b['count']:
            row['world_delta_cm']=b['estimated_peak_cm']-a['estimated_peak_cm']
            row['true_world_delta_cm']=b['true_peak_cm']-a['true_peak_cm']
            for view in views:
                row[view]={key:b[view][key]-a[view][key] for key in a[view]}
        results.append(row)
        print(clip,cutoff,a['count'],b['count'],row.get('world_delta_cm'),row.get('true_world_delta_cm'),row.get('front'))
(here/'stereo-retry-results.json').write_text(json.dumps(results,indent=2)+'\n')
