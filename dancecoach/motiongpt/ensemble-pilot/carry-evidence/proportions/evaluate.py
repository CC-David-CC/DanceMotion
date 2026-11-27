"""Score frozen fixed-view candidates after opening the withheld projection arrays."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment

rule=json.loads((here/'protocol.json').read_text())
scores={}
from reference_cases import CASES,score_inputs
for entry in CASES:
    case,_,_,_,cross_view=entry
    shots,refs,anchors,reversal=score_inputs(*entry)
    path=here/(case+'-predictions.json')
    rows=json.loads(path.read_text())
    assert {(r['track'],r['tick']) for r in rows}=={(k,s['tick']) for k,(t,_) in anchors.items()
            for s in shots if s['view']=='front' and s['tick']>t}
    counts={}
    by_tick=[]
    for row in rows:
        tick=row['tick']
        anchor_tick,person=anchors[row['track']]
        phase='before' if tick<reversal else 'after'
        detail=dict(track=row['track'],tick=tick,phase=phase)
        for mode in rule['variants']:
            detection=row[mode]
            observed=refs[tick,'front'].get(detection)
            outcome=('withheld' if detection is None else 'unresolved' if person is None or observed is None
                     else 'correct' if person==observed else 'wrong')
            detail[mode]=outcome
            counts.setdefault(mode,{}).setdefault(phase,Counter())[outcome]+=1
        by_tick.append(detail)
    # Only an anchor preceding the crossing can establish cross-interval continuity.
    bridge={}
    for mode in rule['variants']:
        eligible=[r[mode] for r in by_tick if r['phase']=='after' and anchors[r['track']][0]<reversal]
        bridge[mode]=dict(eligible=len(eligible),**Counter(eligible))
    opportunities=Counter()
    for row in by_tick:
        t=row['tick']
        first_tick,person=anchors[row['track']]
        if first_tick>=reversal or t<reversal or row['two_distinguishable']!='withheld' or person is None:
            continue
        present=[v for v in ('front','orbit') if person in refs[t,v].values()]
        opportunities['+'.join(present) or 'neither']+=1
    scores[case]=dict(available_detections_on_strict_post_crossing_misses=opportunities,
                      predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      crossing_view=cross_view,reversal_tick=reversal,initial_anchors=anchors,
                      outcomes=counts,post_crossing_from_pre_crossing_anchor=bridge)
    (here/(case+'-scored.json')).write_text(json.dumps(by_tick,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
print(json.dumps(scores,indent=2))
