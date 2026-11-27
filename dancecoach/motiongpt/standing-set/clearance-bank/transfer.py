"""Apply frozen fusion to the two-person clips using the original reviewer tap rule."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
here=Path(__file__).resolve().parent
anchored=here.parents[1]/'ensemble-pilot/skinned-crossing/anchored'
sys.path.insert(0,str(anchored/'reviewer'))
from camera_clearance import arm_observation

weights=np.load(here/'vitpose-fusion.npz')['weights']
scene=anchored/'placement'
observed=json.loads((scene/'carry/predictions.json').read_text())
trained=json.loads((here/'vitpose-native.json').read_text())
assert trained['model_hashes']==observed['model_hashes']
poses={(r['case'],r['tick'],r['view']):r['poses'] for r in observed['rows']}
report={}
for case in ['stand','wave']:
    uv={v:np.load(scene/case/(v+'-targets.npy')) for v in ('front','orbit')}
    xyz=np.load(scene/case/'mesh.npz')['xyz']
    rows=[]
    counts=Counter()
    for tick,people in enumerate(xyz):
        for n,joints in enumerate(people):
            for side,s,w in [('left',16,20),('right',17,21)]:
                values=[1.]
                original_positive=True
                for view in uv:
                    target=uv[view][tick,n]
                    original_positive &= bool(target[s,1]>target[w,1])
                    arm=arm_observation(poses[case,tick,view],target[[1,2]].mean(axis=0),side)
                    if arm is None:
                        continue
                    points=arm[0]
                    values.extend((points[0,1]-points[1:,1])/np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
                est=float(values@weights) if len(values)==5 else None
                truth=bool(joints[w,2]>joints[s,2])
                call='withheld' if est is None or abs(est)<.1 else ('correct' if (est>0)==truth else 'wrong')+('_above' if est>0 else '_below')
                counts[call]+=1
                rows.append(dict(tick=tick,person=n,side=side,world_above=truth,original_positive=original_positive,estimate=est,call=call))
    report[case]=dict(counts=counts,rows=rows)
    print(case,counts,Counter(r['call'] for r in rows if r['original_positive']))
(here/'transfer.json').write_text(json.dumps(report))
