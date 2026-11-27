"""Compare saved decisions against reference identity after the observer exits."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from reference_assignment import reference_assignment
rule=json.loads((here/'protocol.json').read_text())
dest=here.parents[2]/'site/7/stereo-tracks'
dest.mkdir(exist_ok=True,parents=True)
summary={}
for rig,scene in [('changed','transfer-scenes/physical-six/blender-shared'),('earlier','transfer-scenes/physical-six/blender-original'),
                  ('sweeps','scenes/ensemble_a-10/blender-shared'),('steps','scenes/ensemble_b-10/blender-shared')]:
    base=here.parent/scene
    report=json.loads((base/'report.json').read_text())
    input_path=here/(rig+'-inputs.json')
    shots=json.loads(input_path.read_text())
    matches={}
    for shot in shots:
        v,t=shot['view'],shot['tick']
        with np.load(base/(v+'.npz')) as a:
            frame,=np.flatnonzero(a['ticks']==t)
            matches[t,v],_=reference_assignment(shot['poses'],a['uv_px'][frame],report['joints'])
    decisions=here/(rig+'-decisions.json')
    rows=json.loads(decisions.read_text())
    for r in rows:
        ids=[matches[r['tick'],v].get(i) for v,i in zip(r['views'],r['detections'])]
        r['reference_ids']=[None if i is None else report['tracks'][i]['id'] for i in ids]
        r['outcome']='unresolved' if None in ids else 'same' if ids[0]==ids[1] else 'different'
    measures={}
    denominator=len(set(s['tick'] for s in shots))*10*len(report['tracks'])
    for label,subset in [('Stereo alone',rows),('Upright torso',[r for r in rows if r['track'] is not None]),
                         ('Repeat observation',[r for r in rows if r['observations']>=rule['confirm_observations']])]:
        good=sum(r['outcome']=='same' for r in subset)
        measures[label]=dict(reported=len(subset),correct=good,different=sum(r['outcome']=='different' for r in subset),
                             unresolved=sum(r['outcome']=='unresolved' for r in subset),missed_correct=denominator-good)
    groups=defaultdict(list)
    for r in rows:
        if r['track'] is not None:groups[tuple(r['views']),r['track']].append(r)
    transitions=switches=unverified=0
    for history in groups.values():
        for prev,cur in zip(history,history[1:]):
            if prev['outcome']!= 'same' or cur['outcome']!='same':
                unverified+=1
                continue
            transitions+=1
            switches+=prev['reference_ids'][0]!=cur['reference_ids'][0]
    summary[rig]=dict(opportunities=denominator,methods=measures,verified_transitions=transitions,
                      verified_switches=switches,unverified_transitions=unverified,
                      input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                      decisions_sha256=hashlib.sha256(decisions.read_bytes()).hexdigest())
    if rig in ('changed','earlier'):
        wrists=json.loads((here.parents[2]/f'site/6/ensemble-views/transfer/{rig}-wrist-decisions.json').read_text())
        trusted={(r['tick'],tuple(r['views']),tuple(r['detections'])) for r in rows if r['observations']>=rule['confirm_observations']}
        kept=[w for w in wrists if (w['tick'],tuple(w['views']),tuple(w['detection_ids'])) in trusted]
        summary[rig]['wrist_accuracy_with_confirmed_track']=dict(reported=len(kept),correct=sum(w['accurate'] for w in kept))
    (dest/(rig+'.json')).write_text(json.dumps(rows,separators=(',',':'))+'\n')
(dest/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
for key,s in summary.items():print(key,s['methods'],s['verified_switches'],s['verified_transitions'],s['unverified_transitions'],s.get('wrist_accuracy_with_confirmed_track'))
