"""Score the two-view reading on the alternate raise/stand scene using simulated pelvis taps."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[4]))
from reference_api import shoulder_level_reading

scene = here.parent / 'placement'
rows = json.loads((scene/'carry/predictions.json').read_text())['rows']
poses = {(r['tick'], r['view']): r['poses'] for r in rows if r['case']=='stand'}
targets = {v:np.load(scene/'stand'/f'{v}-targets.npy') for v in ('front','orbit')}
counts = Counter()
separate = {v:Counter() for v in targets}
records = []
for tick in range(len(targets['front'])):
    for person in range(2):
        for side, (src, ref) in {'left':((5,7,9),(16,18,20)), 'right':((6,8,10),(17,19,21))}.items():
            values, truth = {}, {}
            for view, target in targets.items():
                joints = target[tick,person]
                truth[view] = bool(joints[ref[0],1] > joints[ref[-1],1])
                tap = joints[[1,2]].mean(axis=0)
                near = [p for p in poses[tick,view] if np.linalg.norm(
                    np.array(p['points'])[[11,12]].mean(axis=0)-tap)<=15]
                if len(near)!=1:
                    continue
                p = near[0]
                arm = np.array(p['points'])[list(src)]
                lengths = np.linalg.norm(np.diff(arm,axis=0),axis=1)
                if min(p['scores'][i] for i in (*src,11,12))<.2 or min(lengths)<2 or not ((arm>=0)&(arm<[640,480])).all():
                    continue
                value = round(float((arm[0,1]-arm[2,1])/lengths.sum()),3)
                values[view] = value
                separate[view]['correct' if (value>0)==truth[view] else 'wrong']+=1
            reading = shoulder_level_reading(list(values.values()))
            score = reading
            if reading in ('above in both images','below in both images'):
                correct = all(v==(reading=='above in both images') for v in truth.values())
                score = 'correct' if correct else 'wrong'
            counts[score]+=1
            records.append(dict(tick=tick,person=person,side=side,values=values,truth=truth,reading=reading,score=score))
result = dict(case='raise/stand',review='synthetic pelvis taps each instant',counts=counts,single_view=separate,records=records)
(here/'shoulder-scores.json').write_text(json.dumps(result)+'\n')
print(counts,separate)
