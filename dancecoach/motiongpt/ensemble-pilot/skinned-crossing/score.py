from collections import Counter
import json,hashlib,sys
from pair import poses,read,here,root,np
from reference_assignment import reference_assignment
ref=root/'carry-evidence/proportions'
sys.path.insert(0,str(ref))
from reference_cases import CASES,score_inputs
det=ref/'stereo/vitpose/person-detector'
assert read(here/'native.json')['sha256']==read(det/'native.json')['sha256']
assert read(here/'predictions.json')['model_hashes']==read(det/'predictions.json')['model_hashes']
assert read(here/'predictions.json')['manifest_sha256']==hashlib.sha256((here/'boxes.json').read_bytes()).hexdigest()
rows=poses()
pairs={(r['case'],r['tick']):r['pairs'] for r in read(here/'pairs.json')}
boxes={(r['case'],r['tick'],r['view']):r for r in read(here/'boxes.json')}
assert len(rows)==len(boxes)==404 and len(pairs)==202
summary={}
for entry in CASES:
    case,_,_,scene,_=entry
    cap=root/scene/'blender-shared'
    report=read(cap/'report.json')
    shots,_,anchors,_=score_inputs(*entry)
    targets={r['tick']:anchors[r['track']][1] for r in read(ref/'stereo/geometry-diagnostic.json')[case]['rows']}
    views=['front','orbit']
    xy={v:np.load(here/case/(v+'-targets.npy')) for v in views}
    captures=read(here/case/'capture.json')
    assert len(captures)==202
    score=Counter()
    for c in captures:
        t,v=c['tick'],c['view']
        assert c['sha256']==boxes[case,t,v]['sha256']==hashlib.sha256((here/case/v/f'{t:04d}.png').read_bytes()).hexdigest()
    for t in range(101):
        refs={}
        for v in views:
            p=rows[case,t,v]
            refs[v],_=reference_assignment(p,xy[v][t],report['joints'])
            score[v+'_boxes']+=len(p)
            score[v+'_missing_torsos']+=2-len(refs[v])
        same=set()
        for i,j in pairs[case,t]:
            a,b=refs['front'].get(i),refs['orbit'].get(j)
            outcome='unresolved' if None in (a,b) else 'same' if a==b else 'mixed'
            score[outcome]+=1
            if outcome=='same':same.add(a)
        if t in targets:
            score['hard_target_paired']+=targets[t] in same
            score['hard_target_both_views']+=all(targets[t] in r.values() for r in refs.values())
    summary[case]=dict(max_blender_joint_residual_px=max(c['max_joint_residual_px'] for c in captures),
                       previously_failed_instants=len(targets),counts=score)
(here/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
