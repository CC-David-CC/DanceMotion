from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment
from pair_views import TORSO
def read(path):return json.loads(path.read_text())
names=read(root/'crossing-scenes/orbit-two/blender-shared/report.json')['joints']
suffix='-floor' if '--floor' in sys.argv else ''
summary={};details=[]
for rig in ('original','diagonal'):
    folder=here.parent if rig=='original' else here.parent/'placement'
    frozen=read(here/(rig+suffix+'.json'))
    poses={(r['case'],r['tick'],r['view']):r['poses'] for r in read(folder/'carry/predictions.json')['rows']}
    control=read(folder/'scored.json')
    for case in ('wave','stand'):
        cross=read(folder/'scores.json')['results'][case]['crossing_tick']
        refs={}
        for v in ('front','orbit'):
            for t,xy in enumerate(np.load(folder/case/(v+'-targets.npy'))):
                est=[dict(zip(TORSO,[p['points'][j] for j in [5,6,11,12]],strict=True)) for p in poses[case,t,v]]
                refs[t,v],_=reference_assignment(est,xy,names)
        ev=frozen['events'].get(case)
        identities={};anchors={};counts={k:Counter() for k in ['A','B']}
        for i,k in enumerate(counts):
            evidence=[]
            for s in ev['evidence'] if ev else []:
                a,b=s['pairs'][i];t=s['tick']
                evidence.append([refs[t,'front'].get(a),refs[t,'orbit'].get(b)])
            ids={p for pair in evidence for p in pair}
            identities[k]=evidence
            anchors[k]=next(iter(ids)) if len(ids)==1 and None not in ids else None
        for r in frozen['rows']:
            if r['case']!=case:continue
            t=r['tick']
            if not ev or t<ev['effective_tick']:
                assert not r['matched']
                continue
            pairs={a:b for p in r['stereo'] if p['accepted'] for a,b in [p['pair']]}
            for k,i in r['matched'].items():
                if i not in pairs:continue
                a,b=refs[t,'front'].get(i),refs[t,'orbit'].get(pairs[i])
                kind='unresolved' if None in (a,b,anchors[k]) else 'correct' if a==b==anchors[k] else 'wrong'
                counts[k][kind]+=1
                if kind=='correct':
                    counts[k]['near']+=abs(t-cross)<=5;counts[k]['before']+=t<cross;counts[k]['after']+=t>cross
                details.append(dict(rig=rig,case=case,tick=t,track=k,outcome=kind,reference=[a,b]))
        comparison=Counter(r['outcome'] for r in control if ev and r['case']==case and r['tick']>=ev['effective_tick'])
        passed=set(anchors.values())=={0,1} and all(c['before'] and c['near'] and c['after'] and not(c['wrong'] or c['unresolved']) for c in counts.values())
        summary[rig+'_'+case]=dict(anchor_ticks=[s['tick'] for s in ev['evidence']] if ev else [],evidence_identities=identities,
            reference_ids=anchors,counts=counts,control_same_time_range=comparison,passed=bool(passed),crossing_reference_tick=cross)
(here/('scores'+suffix+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
(here/('scored'+suffix+'.json')).write_text(json.dumps(details,indent=2)+'\n')
print(json.dumps(summary,indent=2))
