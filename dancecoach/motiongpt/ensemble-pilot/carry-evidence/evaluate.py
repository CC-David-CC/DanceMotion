"""Score frozen claims against fixed and moving camera reference assignments separately."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment
site=root.parents[1]/'site/7'
rule=json.loads((here/'protocol.json').read_text())
summary={}
for case in ['travel','orbit']:
    if case=='travel':
        folder=root/'travel-scenes/travel-two/blender-shared'
        inputs=root/'travel/inputs.json'
        refs=json.loads((site/'travel/evaluation.json').read_text())['tracks']
        truth={(r['tick'],int(k)):r for k,h in refs.items() for r in h if r['state']=='fixed'}
    else:
        folder=root/'crossing-scenes/orbit-two/blender-shared'
        inputs=root/'crossing/dense-inputs.json'
        refs=json.loads((site/'crossing/fixed-view/dense.json').read_text())
        truth={(r['tick'],r['track']):r for r in refs if r['state']=='fixed'}
    report=json.loads((folder/'report.json').read_text())
    ids=[t['id'] for t in report['tracks']]
    matches={}
    with np.load(folder/'orbit.npz') as labels:
        for s in json.loads(inputs.read_text()):
            if s['view']=='orbit':
                t=s['tick']
                matches[t],_=reference_assignment(s['poses'],labels['uv_px'][t],report['joints'])
    path=here/(case+'-decisions.json')
    rows=json.loads(path.read_text())
    assert set(truth)=={(r['tick'],r['track']) for r in rows}
    for r in rows:
        ref=truth[r['tick'],r['track']]
        r['fixed_outcome']=ref['outcome']
        who=matches[r['tick']].get(r['moving_candidate'])
        r['moving_agrees_with_fixed']=None if who is None or ref['reference'] is None else ids[who]==ref['reference']
    methods={}
    for name in rule['conditions']:
        selected=[r for r in rows if name in r['accepted']]
        counts={o:sum(r['fixed_outcome']==o for r in selected) for o in ['correct','wrong','unresolved']}
        methods[name]=dict(reported=len(selected),**counts,moving_agrees=sum(r['moving_agrees_with_fixed'] is True for r in selected),
                           moving_disagrees=sum(r['moving_agrees_with_fixed'] is False for r in selected))
    summary[case]=dict(decision_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),methods=methods)
    (here/(case+'-scored.json')).write_text(json.dumps(rows,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(dict(protocol=rule,results=summary),indent=2)+'\n')
print(json.dumps(summary,indent=2))
