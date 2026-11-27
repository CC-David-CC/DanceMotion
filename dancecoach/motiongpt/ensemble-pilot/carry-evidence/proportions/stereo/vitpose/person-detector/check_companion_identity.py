"""Test a continuous fresh companion-camera track across a reused primary person box."""
from collections import Counter
import json
import hashlib
import numpy as np
from freeze import here,root,read
from pair_views import associate,TORSO

out=here/'hold1s'

def key(r):
    return r['case'],r['view'],r['tick']

def read_predictions(directory):
    batch=read(directory/'predictions.json')
    assert batch['manifest_sha256']==hashlib.sha256((directory/'boxes.json').read_bytes()).hexdigest()
    return {key(r):r['poses'] for r in batch['rows']}

fresh=read_predictions(here)
held=read_predictions(out)
cams={}
for case,path in [('travel','travel/inputs.json'),('orbit','crossing/dense-inputs.json')]:
    for shot in read(root/path):
        cams[case,shot['view'],shot['tick']]=np.array(shot['K'])@np.array(shot['extrinsic'])[:3]

def torso(p):
    return {name:p['points'][i] for name,i in zip(TORSO,(5,6,11,12)) if p['scores'][i]>=.2}

def partner(source,others,cameras):
    compatible=[j for j,p in enumerate(others) if associate([torso(source)],[torso(p)],cameras)]
    return compatible[0] if len(compatible)==1 else None

def close(a,b):
    x,y=torso(a),torso(b)
    if len(x)!=4 or len(y)!=4:
        return False
    x=np.array([x[n] for n in TORSO])
    y=np.array([y[n] for n in TORSO])
    scale=np.linalg.norm(x[:2].mean(0)-x[2:].mean(0))
    return np.linalg.norm(x-y,axis=1).mean()<=.25*scale

def trace(item,companion):
    case,view,end=key(item)
    other='orbit' if view=='front' else 'front'
    start=item['donor_tick']
    def at(t):return companion[case,other,t]
    def matrices(t):return [cams[case,v,t] for v in (view,other)]
    source,=fresh[case,view,start]
    current,=held[case,view,end]
    anchor=partner(source,at(start),matrices(start))
    candidate=partner(current,at(end),matrices(end))
    row=dict(case=case,view=view,tick=end,donor_tick=start,companion_count_at_donor=len(at(start)),companion_count_now=len(at(end)),anchor=anchor,current_partner=candidate)
    index=anchor
    reason='supported'
    if anchor is None:
        reason='no unique donor stereo match'
    elif candidate is None:
        reason='no unique current stereo match'
    else:
        for t in range(start+1,end+1):
            prev,now=at(t-1),at(t)
            links=[j for j,p in enumerate(now) if close(prev[index],p)]
            if len(links)!=1 or sum(close(p,now[links[0]]) for p in prev)!=1:
                reason='companion track lost or ambiguous'
                break
            index=links[0]
        if reason=='supported' and index!=candidate:
            reason='different companion track'
    return dict(row,reason=reason)

variants={'person_boxes':fresh,'pose_boxes':read_predictions(here.parent)}
decisions=[dict(trace(item,stream),companion_source=method)
           for method,stream in variants.items() for item in read(out/'boxes.json')]
(out/'companion-decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
truth={key(r):r for r in read(out/'identity-scores.json')}
counts=Counter((row['companion_source'],row['reason'],truth[key(row)]['outcome']) for row in decisions)
summary=[dict(companion=k[0],decision=k[1],outcome=k[2],count=v) for k,v in sorted(counts.items())]
(out/'companion-evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
for name in variants:
    rows=[r for r in decisions if r['companion_source']==name]
    print(name,Counter(r['reason'] for r in rows))
    print('supported',Counter(truth[key(r)]['outcome'] for r in rows if r['reason']=='supported'))
