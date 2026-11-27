"""Evaluate carried detections and their stereo associations against held-out identities."""
from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from pair import read,poses,root
from reference_assignment import reference_assignment
ref=root/'carry-evidence/proportions'
sys.path.insert(0,str(ref))
from reference_cases import CASES,score_inputs

original=poses(here.parent)
updated=poses(here)
pred=read(here/'predictions.json')
assert pred['model_hashes']==read(here.parent/'predictions.json')['model_hashes']
assert pred['manifest_sha256']==hashlib.sha256((here/'boxes.json').read_bytes()).hexdigest()
manifest={(r['case'],r['tick'],r['view']):r for r in read(here/'boxes.json')}
def pairs(folder):
    return {(r['case'],r['tick']):r['pairs'] for r in read(folder/'pairs.json')}
baseline=pairs(here.parent)
carried=pairs(here)
summary={}
log=[]
for entry in CASES:
    case,_,_,scene,_=entry
    joints=read(root/scene/'blender-shared/report.json')['joints']
    _,_,anchors,_=score_inputs(*entry)
    targets={r['tick']:anchors[r['track']][1] for r in read(ref/'stereo/geometry-diagnostic.json')[case]['rows']}
    truth={v:np.load(here.parent/case/(v+'-targets.npy')) for v in ('front','orbit')}
    counts=defaultdict(Counter)
    seeds={}
    for t in range(101):
        ids={}
        for v in truth:
            key=case,t,v
            xy=truth[v][t]
            low,high=xy.min(axis=1),xy.max(axis=1)
            inter=np.prod(np.maximum(0,high.min(axis=0)-low.max(axis=0)))
            overlapping=inter/(np.prod(high-low,axis=1).sum()-inter)>=.25
            group=v+('_overlap' if overlapping else '_apart')
            for mode,stream in [('native',original),('carry',updated)]:
                mapping,_=reference_assignment(stream[key],xy,joints)
                ids[v,mode]=mapping
                counts[group][mode+'_resolved']+=len(mapping)
            counts[group]['dancer_ticks']+=len(xy)
            for i,(stamp,index) in enumerate(manifest[key]['origins']):
                if stamp==t:
                    seeds[v,t,index]=ids[v,'native'].get(index)
                    continue
                who=ids[v,'carry'].get(i)
                seed=seeds[v,stamp,index]
                result='unresolved' if None in (seed,who) else 'same' if seed==who else 'switched'
                counts['carried_identity'][result]+=1
                log.append(dict(case=case,tick=t,view=v,seed_tick=stamp,seed_index=index,result=result))
        for mode,stream in [('native',baseline),('carry',carried)]:
            same=set()
            for i,j in stream[case,t]:
                a,b=ids['front',mode].get(i),ids['orbit',mode].get(j)
                kind='unresolved' if None in (a,b) else 'same' if a==b else 'mixed'
                counts[mode+'_pairs'][kind]+=1
                if mode=='carry' and [i,j] not in baseline[case,t]:
                    counts['new_pair_outcomes'][kind]+=1
                if kind=='same':same.add(a)
            if t in targets:counts[mode+'_pairs']['hard_target']+=targets[t] in same
    summary[case]=counts
(here/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
(here/'identity-audit.json').write_text(json.dumps(log,indent=2)+'\n')
print(json.dumps(summary,indent=2))
