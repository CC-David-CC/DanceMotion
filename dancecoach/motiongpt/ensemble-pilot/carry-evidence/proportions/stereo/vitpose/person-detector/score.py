from collections import Counter,defaultdict
import json,sys
import numpy as np
from box_assignment import box_assignment
from freeze import streams,here,root,read

sys.path.insert(0,str(here.parents[2]))
from reference_cases import CASES,score_inputs
from reference_assignment import reference_assignment

poses=streams()
pairs={(r['case'],r['tick']):r for r in read(here/'pairs.json')}
boxes={}
for method,folder in [('previous',here.parent),('detector_vitpose',here),('reference_box_diagnostic',here/'reference-box')]:
    boxes[method]={(r['case'],r['tick'],r['view']):r['boxes'] for r in read(folder/'boxes.json')}
boxes['native']=boxes['detector_vitpose']
diagnostic=read(here.parents[1]/'geometry-diagnostic.json')
raw={(r['case'],r['tick'],r['view']):r['people'] for r in read(here/'native.json')['rows']}
threshold_audit={}
summary={}
for entry in CASES:
    case,_,_,scene,_=entry
    shots,_,anchors,_=score_inputs(*entry)
    target_by_tick={r['tick']:anchors[r['track']][1] for r in diagnostic[case]['rows']}
    cap=root/scene/'blender-shared'
    names=read(cap/'report.json')['joints']
    truth={}
    for v in ['front','orbit']:
        with np.load(cap/(v+'.npz')) as archive:truth[v]=archive['uv_px']
    threshold_audit[case]={}
    for threshold in (.05,.25,.5,.8):
        counts=Counter()
        for t in range(101):
            matched=[]
            for v in ['front','orbit']:
                xywh=[]
                for p in raw[case,t,v]:
                    if p['score']>=threshold:
                        x,y,r,b=p['box']
                        xywh.append([x,y,r-x,b-y])
                who=set(box_assignment(xywh,truth[v][t]).values())
                counts[v+'_proposals']+=len(xywh)
                counts[v+'_matched']+=len(who)
                matched.append(who)
            common=matched[0]&matched[1]
            counts['both_views_matched_dancer_ticks']+=len(common)
            counts['prior_failure_target_box_in_both_views']+=t in target_by_tick and target_by_tick[t] in common
        threshold_audit[case][str(threshold)]=counts
    results={}
    for method,source in poses.items():
        views=defaultdict(Counter)
        outcomes=Counter()
        prior=Counter()
        for t in range(101):
            refs={}
            for v in ['front','orbit']:
                key=case,t,v
                xy=truth[v][t]
                people=source[key]
                supplied=boxes[method][key]
                assert len(people)==len(supplied)
                bbox=box_assignment(supplied,xy)
                refs[v],_=reference_assignment(people,xy,names)
                c=views[v]
                c['reference_dancer_frames']+=len(xy)
                c['boxes']+=len(supplied)
                c['unmatched_reference_boxes']+=len(xy)-len(bbox)
                c['missing_torsos']+=len(xy)-len(refs[v])
                for i,identity in bbox.items():
                    outcome=('torso_unresolved' if i not in refs[v] else 'torso_same' if refs[v][i]==identity else 'torso_switched')
                    c['matched_box_'+outcome]+=1
            paired=set()
            for i,j in pairs[case,t][method]:
                a,b=refs['front'].get(i),refs['orbit'].get(j)
                outcome='unresolved' if a is None or b is None else 'same' if a==b else 'mixed'
                outcomes[outcome]+=1
                if outcome=='same':paired.add(a)
            if t in target_by_tick:
                target=target_by_tick[t]
                if target in paired:prior['paired_target']+=1
                elif all(target in r.values() for r in refs.values()):prior['both_visible_unpaired']+=1
                else:prior['missing_matched_torso']+=1
        results[method]=dict(views=views,pairs=outcomes,prior_failed_target_instants=prior)
    summary[case]=results
(here/'threshold-diagnostic.json').write_text(json.dumps(threshold_audit,indent=2)+'\n')
(here/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
for case,result in summary.items():
    for name,r in result.items():print(case,name,r['pairs'],r['prior_failed_target_instants'],dict(r['views']['front']))
