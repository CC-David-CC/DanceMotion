import hashlib
import json
from collections import defaultdict,Counter
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment

capture=root/'crossing-scenes/orbit-two/blender-shared'
report=json.loads((capture/'report.json').read_text())
ids=[t['id'] for t in report['tracks']]
site=root.parents[1]/'site/7/crossing/fixed-view'
site.mkdir(exist_ok=True)
cross=json.loads((site.parent/'scores.json').read_text())['cross_tick']
summary={}
for mode in ('dense','sparse','perfect'):
    decisions=here/(mode+'-decisions.json')
    rows=json.loads(decisions.read_text())
    shots=json.loads((here.parent/(mode+'-inputs.json')).read_text())
    matches={}
    for s in shots:
        v,t=s['view'],s['tick']
        with np.load(capture/(v+'.npz')) as f:
            matches[t,v],_=reference_assignment(s['poses'],f['uv_px'][t],report['joints'])
    groups=defaultdict(list)
    bystate=defaultdict(Counter)
    for r in rows:
        state,tick,k=r['state'],r['tick'],r['track']
        assert (state=='fixed')==(r['orbit'] is None and r['center_m'] is None)
        first=matches[tick,'front'].get(r['front'])
        ref=first
        if state=='stereo' and matches[tick,'orbit'].get(r['orbit'])!=first:ref=None
        r['reference']=None if ref is None else ids[ref]
        history=groups[k]
        anchor=history[0]['reference'] if history else r['reference']
        r['outcome']='unresolved' if None in (anchor,r['reference']) else 'correct' if anchor==r['reference'] else 'wrong'
        r['reacquisition']=bool(history and history[-1]['state']=='fixed' and state=='stereo')
        history.append(r)
        bystate[state][r['outcome']]+=1
        if r['reacquisition']:bystate['reacquired'][r['outcome']]+=1
    bridges=[]
    for k,history in groups.items():
        before=[i for i,r in enumerate(history) if r['state']=='stereo' and r['tick']<=cross-10]
        after=[i for i,r in enumerate(history) if r['state']=='stereo' and r['tick']>=cross+10]
        if before and after:
            segment=history[before[-1]:after[0]+1]
            bridges.append(dict(track=k,first=segment[0]['tick'],last=segment[-1]['tick'],
                                reference=history[0]['reference'],verified=all(r['outcome']=='correct' for r in segment),
                                observed_ticks=len(segment),max_gap_s=float(np.diff([r['tick'] for r in segment]).max()/50)))
    summary[mode]=dict(opportunities=len(shots),counts=bystate,tracks=len(groups),bridges=bridges,
        decisions_sha256=hashlib.sha256(decisions.read_bytes()).hexdigest())
    (site/(mode+'.json')).write_text(json.dumps(rows,separators=(',',':'))+'\n')
(site/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
