"""Score both detections, including cases in which the two views select the same wrong person."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from reference_cases import CASES,score_inputs

modes=json.loads((here/'protocol.json').read_text())['variants']
summary={}
for entry in CASES:
    case=entry[0]
    shots,refs,anchors,reversal=score_inputs(*entry)
    fixed={(r['tick'],r['track']):r['two_distinguishable'] for r in
           json.loads((here.parent/(case+'-scored.json')).read_text())}
    path=here/(case+'-predictions.json')
    rows=json.loads(path.read_text())
    assert len(fixed)==len(rows) and set(fixed)=={(r['tick'],r['track']) for r in rows}
    counts={mode:Counter() for mode in modes}
    all_counts={mode:Counter() for mode in modes}
    changes={mode:Counter() for mode in modes}
    missed={mode:Counter() for mode in modes}
    scored=[]
    for row in rows:
        t,k=row['tick'],row['track']
        t0,target=anchors[k]
        bridge=t0<reversal<=t
        detail=dict(tick=t,track=k,post_crossing=bridge,fixed=fixed[t,k])
        for mode in modes:
            pair=row[mode]
            outcome='withheld'
            if pair is not None:
                identities=[refs[t,v].get(i) for v,i in zip(('front','orbit'),pair,strict=True)]
                if target is None or None in identities:
                    outcome='unresolved'
                elif identities==[target,target]:
                    outcome='correct'
                elif identities[0]==identities[1]:
                    outcome='both_wrong'
                else:
                    outcome='mixed_identities'
            all_counts[mode][outcome]+=1
            detail[mode]=outcome
            if bridge:
                counts[mode][outcome]+=1
                changes[mode][fixed[t,k]+' to '+outcome]+=1
                if outcome=='withheld' and target is not None:
                    possible=[(i,j) for i,j in row['geometric_pairs']
                              if refs[t,'front'].get(i)==refs[t,'orbit'].get(j)==target]
                    if possible:
                        reason='geometric pair available'
                    elif all(target in refs[t,v].values() for v in ('front','orbit')):
                        reason='both detections available but unpaired'
                    else:
                        reason='missing reference-matched detection'
                    missed[mode][reason]+=1
        scored.append(detail)
    summary[case]=dict(prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       all_track_ticks=all_counts,post_crossing=counts,changes_from_strict_fixed=changes,
                       withheld_diagnostic=missed)
    (here/(case+'-scored.json')).write_text(json.dumps(scored,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
