"""Use the withheld projected torso assignments to evaluate frozen histories."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pair import read,poses,root
from reference_assignment import reference_assignment
ref=root/'carry-evidence/proportions'
sys.path.insert(0,str(ref))
from reference_cases import CASES,score_inputs

people=poses(here.parent)
frozen=read(here/'frozen.json')
summary={}
details=[]
for entry in CASES:
    case,_,_,scene,_=entry
    _,_,anchors,_=score_inputs(*entry)
    targets={r['tick']:anchors[r['track']][1] for r in read(ref/'stereo/geometry-diagnostic.json')[case]['rows']}
    names=read(root/scene/'blender-shared/report.json')['joints']
    refs={}
    for v in ['front','orbit']:
        truth=np.load(here.parents[1]/case/(v+'-targets.npy'))
        for t,xy in enumerate(truth):
            refs[v,t],_=reference_assignment(people[case,t,v],xy,names)
    first_ids={}
    counts=defaultdict(Counter)
    mixed_runs=Counter()
    for r in frozen:
        if r['case']!=case:continue
        t=r['tick']
        ids=[refs[v,t].get(i) for v,i in zip(('front','orbit'),r['pair'],strict=True)]
        state='unresolved' if None in ids else 'same' if ids[0]==ids[1] else 'mixed'
        run=r['start'],str(r['tracks'])
        if state=='mixed':mixed_runs[run]+=1
        modes=['all']
        if r['age']>=3:
            modes.append('three_frames')
            if min(r['distinct_seeds'])>=2:modes.append('three_frames_two_seeds')
        for mode in modes:
            counts[mode][state]+=1
            if state=='same':
                first=first_ids.setdefault((mode,run),ids[0])
                counts[mode]['changed_from_first_resolved_same_person']+=ids[0]!=first
                counts[mode]['hard_target']+=ids[0]==targets.get(t)
        details.append(dict(**r,identities=ids,outcome=state,modes=modes))
    summary[case]=dict(counts=counts,max_mixed_ticks_in_one_run=max(mixed_runs.values(),default=0))
(here/'scored.json').write_text(json.dumps(details,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
