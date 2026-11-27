from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from reference_assignment import reference_assignment
from pair_views import TORSO
def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
rows=read(here/'carry/predictions.json')
assert rows['manifest_sha256']==digest(here/'carry/boxes.json')
assert rows['model_hashes']==read(here.parent/'carry/predictions.json')['model_hashes']
pred={(r['case'],r['view'],r['tick']):r['poses'] for r in rows['rows']}
boxes={(r['case'],r['view'],r['tick']):r for r in read(here/'carry/boxes.json')}
frozen=read(here/'frozen.json')
out={}
details=[]
for case,scene in [('travel','travel-scenes/travel-two'),('orbit','crossing-scenes/orbit-two')]:
    captures=read(here/case/'capture.json')
    assert len(captures)==202
    for r in captures:
        key=case,r['view'],r['tick']
        assert r['sha256']==boxes[key]['sha256']==digest(here/case/r['view']/f"{r['tick']:04d}.png")
    ref=read(here.parents[1]/scene/'blender-shared/report.json')
    refs={}
    reversals={}
    for v in ('front','orbit'):
        xy=np.load(here/case/(v+'-targets.npy'))
        sign=np.sign(xy[:,0,0,0]-xy[:,1,0,0])
        reversals[v]=(np.flatnonzero(np.diff(sign))+1).tolist()
        for tick,tr in enumerate(xy):
            poses=[dict(zip(TORSO,[p['points'][j] for j in (5,6,11,12)],strict=True)) for p in pred[case,v,tick]]
            refs[v,tick],_=reference_assignment(poses,tr,ref['joints'])
    counts=defaultdict(Counter)
    near={f'{v}_{t}':Counter() for v,ticks in reversals.items() for t in ticks}
    for row in frozen:
        if row['case']!=case:continue
        t=row['tick']
        for r in row['candidates']:
            ids=[refs[v,t].get(i) for v,i in zip(('front','orbit'),r['pair'],strict=True)]
            result='unresolved' if None in ids else 'same' if ids[0]==ids[1] else 'mixed'
            for mode in (['baseline','multijoint'] if r['accepted'] else ['baseline']):
                counts[mode][result]+=1
                for v,ticks in reversals.items():
                    for change in ticks:
                        if abs(t-change)<=5 and result=='same':near[f'{v}_{change}'][mode]+=1
            details.append(dict(case=case,tick=t,**r,identities=ids,outcome=result))
    kept=counts['multijoint']
    passed=bool(near and counts['baseline']['same'] and kept['same']>=counts['baseline']['same']/2 and not kept['unresolved'] and not kept['mixed'] and all(n['multijoint'] for n in near.values()))
    out[case]=dict(counts=counts,reversals=reversals,near_crossing=near,passed=passed,
        max_projection_residual_px=max(r['max_joint_residual_px'] for r in captures))
(here/'scored.json').write_text(json.dumps(details,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(dict(results=out,frozen_sha256=digest(here/'frozen.json')),indent=2)+'\n')
print(json.dumps(out,indent=2))
