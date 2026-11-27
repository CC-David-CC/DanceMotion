"""Apply the fixed multi-joint rule to the previously scored history failures."""
from collections import Counter,defaultdict
from pathlib import Path
import json,numpy as np
from observe import decide
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
rows=read(here.parent/'carry/predictions.json')['rows']
poses={(r['case'],r['view'],r['tick']):r['poses'] for r in rows}
decisions={}
for case in ('travel','orbit'):
    shots=read(here.parent/case/'scene.json')['shots']
    cams={(s['view'],s['tick']):np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in shots}
    for t in range(101):
        views=['front','orbit']
        for r in decide([poses[case,v,t] for v in views],[cams[v,t] for v in views]):
            decisions[case,t,tuple(r['pair'])]=r
history=read(here.parent/'carry/history/scored.json')
assert len(history)==len(decisions)
counts=defaultdict(Counter)
for r in history:
    d=decisions[r['case'],r['tick'],tuple(r['pair'])]
    if d['accepted']:counts[r['case']][r['outcome']]+=1
(here/'historical-scores.json').write_text(json.dumps(counts,indent=2)+'\n')
print(counts)
