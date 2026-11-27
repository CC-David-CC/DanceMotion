"""Open simulator identities after the observer has frozen its tracks."""
from collections import Counter,defaultdict
import json,hashlib,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
base=here
root=base.parents[1]
placement=len(sys.argv)>1 and sys.argv[1]=='--placement'
if placement:here=base/'placement'
sys.path.insert(0,str(root))
from pair_views import TORSO
from reference_assignment import reference_assignment
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pred=read(here/'carry/predictions.json')
assert pred['manifest_sha256']==digest(here/'carry/boxes.json')
assert pred['model_hashes']==read(base.parent/'carry/predictions.json')['model_hashes']
rows={(r['case'],r['tick'],r['view']):r['poses'] for r in pred['rows']}
boxes={(r['case'],r['tick'],r['view']):r for r in read(here/'carry/boxes.json')}
names=read(root/'crossing-scenes/orbit-two/blender-shared/report.json')['joints']
frozen=read(here/'frozen.json')
if placement:
    old=read(base/'frozen.json')
    assert [(r['case'],r['tick'],r['initial'],r['matched']) for r in old]==[(r['case'],r['tick'],r['initial'],r['matched']) for r in frozen]
summary={};details=[]
for case in ['wave','stand']:
    cfg=read(here/case/'scene.json')
    captures=read(here/case/'capture.json')
    assert len(captures)==202
    for c in captures:
        v,t=c['view'],c['tick']
        if placement and v=='front':assert c['sha256']==digest(base/case/v/f'{t:04d}.png')
        assert c['sha256']==boxes[case,t,v]['sha256']==digest(here/case/v/f'{t:04d}.png')
    refs={}
    for v in ('front','orbit'):
        xy=np.load(here/case/(v+'-targets.npy'))
        for t,tr in enumerate(xy):
            poses=[dict(zip(TORSO,[p['points'][j] for j in (5,6,11,12)],strict=True)) for p in rows[case,t,v]]
            refs[t,v],_=reference_assignment(poses,tr,names)
        if v=='orbit':
            changes=np.flatnonzero(np.diff(np.sign(xy[:,0,0,0]-xy[:,1,0,0])))+1
            if placement:
                cross=read(here/'protocol.json')['windows'][case]
            else:
                assert len(changes)==1
                cross=int(changes[0])
    anchors={}
    init=None
    counts=defaultdict(Counter)
    stages={i:Counter() for i in range(2)}
    for r in frozen:
        if r['case']!=case:continue
        t=r['tick']
        if r['initial']:
            init=t
            anchors={k:refs[t,'front'].get(i) for k,i in r['matched'].items()}
        accepted={a:b for p in r['stereo'] if p['accepted'] for a,b in [p['pair']]}
        if abs(t-cross)<=5:
            for i,stage in stages.items():
                visible=[i in refs[t,v].values() for v in ('front','orbit')]
                stage['front_visible']+=visible[0];stage['orbit_visible']+=visible[1]
                stage['both_visible']+=all(visible)
                stage['both_correct_pair']+=any(refs[t,'front'].get(a)==refs[t,'orbit'].get(b)==i for a,b in accepted.items())
        for k,idx in r['matched'].items():
            ids=[refs[t,'front'].get(idx)]
            target=anchors[k]
            c=counts[k]
            c['front_observed']+=1
            c['front_wrong']+=None not in (ids[0],target) and ids[0]!=target
            c['front_unresolved']+=None in (ids[0],target)
            if idx in accepted:
                ids.append(refs[t,'orbit'].get(accepted[idx]))
                outcome='unresolved' if None in [target,*ids] else 'correct' if all(x==target for x in ids) else 'wrong'
                c[outcome]+=1
                if outcome=='correct':
                    c['before']+=t<cross;c['after']+=t>cross;c['near']+=abs(t-cross)<=5
                details.append(dict(case=case,tick=t,track=k,anchor=target,ids=ids,outcome=outcome))
    gate=init is not None and init<cross and set(anchors.values())=={0,1} and all(
        c['before'] and c['after'] and c['near'] and not(c['wrong'] or c['unresolved']) for c in counts.values())
    summary[case]=dict(performances=[s['source'] for s in cfg['tracks']],crossing_tick=cross,initial_tick=init,
        initial_reference_ids=anchors,actual_order_reversals=changes.tolist(),counts=counts,opportunities_near_crossing=stages,passed=bool(gate),
        max_projection_residual_px=max(c['max_joint_residual_px'] for c in captures))
(here/'scored.json').write_text(json.dumps(details,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(dict(results=summary,frozen_sha256=digest(here/'frozen.json')),indent=2)+'\n')
print(json.dumps(summary,indent=2))
