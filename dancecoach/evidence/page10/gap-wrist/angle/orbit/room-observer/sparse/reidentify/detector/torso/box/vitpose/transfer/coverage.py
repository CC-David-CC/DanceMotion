"""Separate the 2D person-box prerequisite from stereo reporting on the same ticks."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
out={}
loss=json.loads((here.parents[4]/'cotracker-scores.json').read_text())
for policy in ('detected','full'):
    rows=json.loads((here/policy/'detections.json').read_text())['rows']
    scores=json.loads((here/policy/'scores.json').read_text())['scores']
    for name,s in scores.items():
        take,app,method=name.split('/')
        if method!='arm_torso':continue
        relevant=[r for r in rows if (r['take'],r['appearance'])==(take,app) and r['tick']>0]
        detail={}
        for cohort,ticks in [('all',sorted({r['tick'] for r in relevant})),('interruptions',loss[take]['interruptions'])]:
            pairs=[[r for r in relevant if r['tick']==t] for t in ticks]
            assert all(len(pair)==2 for pair in pairs)
            detail[cohort]=dict(tested=len(ticks),both_boxes=sum(all(r['supplied'] for r in pair) for pair in pairs),
                stereo=s[cohort]['reported'],within_10cm=s[cohort]['accurate'])
        out[f'{policy}/{take}/{app}']=detail
(here/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
