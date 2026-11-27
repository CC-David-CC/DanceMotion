"""Compare consented camera inputs and simulated hip taps to the withheld world heights."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
anchored=bank.parents[1]/'ensemble-pilot/skinned-crossing/anchored'
sys.path.insert(0,str(anchored/'reviewer'))
from camera_clearance import arm_observation,world_reading,read
views=('front','orbit')
weights=np.load(bank/'vitpose-fusion.npz')['weights']
model_hashes=read(bank/'vitpose-native.json')['model_hashes']

def predict(arms,cams):
    calls=dict(fusion=None,agreement=None,triangulated_agreement=None)
    if any(a is None for a in arms):
        return calls
    features=[1.]
    for points,_ in arms:
        features.extend((points[0,1]-points[1:,1])/np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
    height=float(features@weights)
    if abs(height)<.1:
        return calls
    sign=height>0
    calls['fusion']=sign
    if not all(abs(raw)>=.1 and (raw>0)==sign for _,raw in arms):
        return calls
    calls['agreement']=sign
    if world_reading(cams,[a[0] for a in arms])==sign:
        calls['triangulated_agreement']=sign
    return calls

def evaluate(case,folder,pred):
    assert pred['model_hashes']==model_hashes
    people={(r['tick'],r['view']):r['poses'] for r in pred['rows'] if r['case']==case}
    shots=read(folder/'scene.json')['shots']
    uv={v:np.load(folder/(v+'-targets.npy')) for v in views}
    cams={(s['tick'],s['view']):np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in shots}
    rows=[]
    for tick in sorted({t for t,v in people}):
        for person in range(2):
            for side in ('left','right'):
                arms=[arm_observation(people[tick,v],uv[v][tick,person,[1,2]].mean(axis=0),side) for v in views]
                calls=predict(arms,[cams[tick,v] for v in views])
                rows.append(dict(tick=tick,person=person,side=side,calls=calls))
    (here/(case+'-calls.json')).write_text(json.dumps(rows))
    xyz=np.load(folder/'mesh.npz')['xyz']
    counts={key:Counter() for key in rows[0]['calls']}
    for r in rows:
        joints=xyz[r['tick'],r['person']]
        i=int(r['side']=='right')
        above=bool(joints[20+i,2]>joints[16+i,2])
        r['above']=above
        for method,call in r['calls'].items():
            label='withheld' if call is None else ('correct' if call==above else 'wrong')+('_above' if call else '_below')
            counts[method][label]+=1
    return dict(counts=counts,actual_above=sum(r['above'] for r in rows),rows=rows)
suite={}
for case in ('stand','wave'):
    suite[case]=evaluate(case,anchored/'placement'/case,read(anchored/'placement/carry/predictions.json'))
suite['duet']=evaluate('duet',here/'capture',read(here/'predictions.json'))
(here/'scores.json').write_text(json.dumps(suite))
for case,r in suite.items():
    print(case,r['actual_above'],r['counts'])
