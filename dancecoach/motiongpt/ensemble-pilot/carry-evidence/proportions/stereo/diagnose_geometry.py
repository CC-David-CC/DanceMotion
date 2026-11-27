"""Post-hoc diagnostic on reference-matched front/orbit detections that failed stereo pairing."""
from collections import Counter
import json
import sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from reference_cases import CASES,score_inputs
from pair_views import TORSO,intersect

def reprojection(a,b,cameras,swap):
    errors=[]
    shared=0
    for name in TORSO:
        side,joint=name.split('_')
        other=(('right' if side=='left' else 'left')+'_'+joint) if swap else name
        if name not in a or other not in b:
            continue
        shared+=1
        pixels=[a[name],b[other]]
        world=intersect(cameras,pixels)
        if world is not None:
            for cam,pixel in zip(cameras,pixels):
                p=cam@np.r_[world,1.]
                errors.append(np.linalg.norm(p[:2]/p[2]-pixel))
    return shared,len(errors)//2,float(np.mean(errors)) if errors else None

result={}
for entry in CASES:
    case=entry[0]
    shots,refs,anchors,reversal=score_inputs(*entry)
    views={(s['tick'],s['view']):s for s in shots}
    counts=Counter()
    rows=[]
    for r in json.loads((here/(case+'-predictions.json')).read_text()):
        t=r['tick']
        start,target=anchors[r['track']]
        if target is None or not start<reversal<=t or r['either_view'] is not None:
            continue
        names=['front','orbit']
        ids=[next((i for i,v in refs[t,n].items() if v==target),None) for n in names]
        if None in ids or ids in r['geometric_pairs']:
            continue
        shots_t=[views[t,n] for n in names]
        cameras=[np.array(s['K'])@np.array(s['extrinsic'])[:3] for s in shots_t]
        a,b=[s['poses'][i] for s,i in zip(shots_t,ids)]
        shared,positive,error=reprojection(a,b,cameras,False)
        reason=('insufficient shared torso joints' if shared<3 else 'insufficient positive depths' if positive<3
                else 'above 3 px' if error>3 else 'lost one-to-one assignment')
        _,flipped,ferr=reprojection(a,b,cameras,True)
        counts[reason]+=1
        if flipped>=3 and ferr<=3:
            counts['passes geometry with opposite-view sides swapped']+=1
        rows.append(dict(tick=t,track=r['track'],reason=reason,mean_reprojection_px=error,swapped_mean_px=ferr))
    result[case]=dict(counts=counts,rows=rows)
(here/'geometry-diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
for case,r in result.items():
    print(case,r['counts'])
