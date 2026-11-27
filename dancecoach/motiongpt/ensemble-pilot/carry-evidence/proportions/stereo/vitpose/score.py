from collections import Counter,defaultdict
import hashlib,json
from pair import here,root,torsos,TORSO
import sys
import numpy as np
sys.path.insert(0,str(here.parents[1]))
from reference_cases import CASES,score_inputs
from reference_assignment import reference_assignment

def load(name):
    return json.loads((here/name).read_text())
new={(r['case'],r['tick'],r['view']):torsos(r) for r in load('predictions.json')['rows']}
pairs={(r['case'],r['tick']):r for r in load('pairs.json')}
failures=load('../geometry-diagnostic.json')
results={}
for entry in CASES:
    case,_,_,scene,_=entry
    shots,refs,anchors,reversal=score_inputs(*entry)
    views={(s['tick'],s['view']):s for s in shots}
    folder=root/scene/'blender-shared'
    names=json.loads((folder/'report.json').read_text())['joints']
    truth={}
    for v in ['front','orbit']:
        with np.load(folder/(v+'.npz')) as f:
            truth[v]=f['uv_px']
    counts=defaultdict(Counter)
    drift=Counter()
    errors=defaultdict(list)
    selected={r['tick']:anchors[r['track']][1] for r in failures[case]['rows']}
    recovered=Counter()
    for t in range(101):
        reassigned={}
        source_indices=[]
        for v in ('front','orbit'):
            old=views[t,v]['poses']
            poses=new[case,t,v]
            reassigned[v],_=reference_assignment(poses,truth[v][t],names)
            for i,person in refs[t,v].items():
                other=reassigned[v].get(i)
                drift['unresolved' if other is None else 'same' if other==person else 'changed']+=1
            if t in selected:
                person=selected[t]
                i=next(i for i,p in refs[t,v].items() if p==person)
                source_indices.append(i)
                common=[k for k in TORSO if k in old[i]]
                for model,pose in [('original',old[i]),('vitpose',poses[i])]:
                    errors[v+'_'+model].append(np.mean([np.linalg.norm(truth[v][t,person,names.index(k)]-pose[k]) for k in common]))
        for model in ('original','vitpose'):
            for i,j in pairs[case,t][model]:
                for policy,mapping in [('source',{'front':refs[t,'front'],'orbit':refs[t,'orbit']}),
                                       ('updated',reassigned if model=='vitpose' else {'front':refs[t,'front'],'orbit':refs[t,'orbit']})]:
                    who=[mapping['front'].get(i),mapping['orbit'].get(j)]
                    outcome='unresolved' if None in who else 'same dancer' if who[0]==who[1] else 'different dancers'
                    counts[model+'_'+policy][outcome]+=1
                    if [i,j]==source_indices and who==[selected.get(t)]*2 and None not in who:
                        recovered[model+'_'+policy]+=1
    results[case]=dict(n_failed=len(selected),recovered_target_pairs_in_failed_set=recovered,
        fixed_set_mean_joint_error_px={k:float(np.mean(e)) for k,e in errors.items()},
        all_frame_pair_counts=counts,updated_assignment_on_original_resolved_detections=drift)
out=dict(predictions_sha256=hashlib.sha256((here/'predictions.json').read_bytes()).hexdigest(),
         pairs_sha256=hashlib.sha256((here/'pairs.json').read_bytes()).hexdigest(),results=results)
(here/'scores.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(results,indent=2))
