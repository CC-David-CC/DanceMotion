"""Evaluate frozen detections by assigning visible torso landmarks to projected dancers."""
from collections import Counter, defaultdict
from itertools import combinations
from pair_views import associate, intersect
import hashlib
import json
from pathlib import Path

import numpy as np
from reference_assignment import reference_assignment

root=Path(__file__).resolve().parent
import sys
crops='--crops' in sys.argv
grid=next((flag for flag in ('--gray-grid','--rgb-grid') if flag in sys.argv),None)
if crops and grid:raise ValueError('Select one crop method')
prefix=grid[2:]+'-' if grid else ('cropped-' if crops else '')
original_rig='--original-rig' in sys.argv
transfer=original_rig or '--transfer' in sys.argv
for comparator in ('ridge','swap','arm-fit','step-fit','rgb-heatmap','shuffled-heatmap','physical-rgb-heatmap','physical-shuffled-heatmap'):
    if '--'+comparator in sys.argv:
        assert grid=='--rgb-grid' and (transfer or '--shared-color' in sys.argv)
        prefix=comparator+'-'+prefix
shared=transfer or '--shared-color' in sys.argv
double=shared or '--double' in sys.argv
render_dir='blender-original' if original_rig else 'blender-shared' if shared else 'blender-640' if double else 'blender'
out=root/('original-observer' if original_rig else 'transfer-observer' if transfer else 'pose-evaluation-shared' if shared else 'pose-evaluation-640' if double else 'pose-evaluation')
site=root.parents[1]/'site/6/ensemble-views'
if transfer:site=site/('transfer/original' if original_rig else 'transfer')
predictions=out/(prefix+'frozen.json')
pred=json.loads(predictions.read_text())
mapping=json.loads((out/'images.json').read_text())
people={mapping[k]:v for k,v in pred['rows'].items()}
torso=('left_shoulder','right_shoulder','left_hip','right_hip')
by_size=defaultdict(Counter)
by_view=defaultdict(Counter)
wrist_counts=Counter()
view_support=defaultdict(Counter)
# Diagnostic fusion with evaluator-supplied dancer association and exact calibration.
# Include all available wrist estimates from matched torsos, even inaccurate ones.
fusion_rows=[]
wrist_locations=Counter()
pair_results=[]
from triangulation import triangulate

for scene in sorted((root/('transfer-scenes' if transfer else 'scenes')).iterdir()):
    if double and not transfer and not scene.name.endswith('-10'):continue
    folder=scene/render_dir
    report=json.loads((folder/'report.json').read_text())
    matrices={(s['view'],s['tick']):np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in report['shots']}
    measurements=defaultdict(list)
    targets={}
    ideal_rays=defaultdict(list)
    observations={}
    references={}
    n=len(report['tracks'])
    names=report['joints']
    overlay={}
    torso_views=Counter()
    wrist_views=Counter()
    for view in ('front','side','diagonal','low','orbit'):
        with np.load(folder/(view+'.npz')) as data:
            data_ticks=data['ticks']
            for i,tick in enumerate(data_ticks):
                frame=f'{tick:04d}.png'
                poses=people[str((folder/view/frame).relative_to(root))]
                xy=data['uv_px'][i]
                pairs,lengths=reference_assignment(poses,xy,names)
                if double and grid=='--rgb-grid':
                    observations[view,int(tick)]=poses,pairs
                    references[int(tick)]=data['joint_positions_world'][i]
                counts=dict(images=1,reference_people=n,detected=len(poses),matched=len(pairs))
                by_size[n].update(counts);by_view[view].update(counts)
                by_person={p:poses[d] for d,p in pairs.items()}
                for p in by_person:torso_views[int(tick),p]+=1
                for p in range(n):
                    for wrist in ('left_wrist','right_wrist'):
                        idx=names.index(wrist)
                        group=report['classes'][str(data['first_surface_class'][i,p,idx])]
                        by_size[n]['reference_wrists']+=1
                        wrist_counts[group+'_total']+=1
                        point=by_person.get(p,{}).get(wrist)
                        if double and grid=='--rgb-grid' and point is not None:
                            opposite=names.index('right_wrist' if wrist=='left_wrist' else 'left_wrist')
                            near_correct=np.linalg.norm(xy[p,idx]-point)<=.25*lengths[p]
                            near_opposite=np.linalg.norm(xy[p,opposite]-point)<=.25*lengths[p]
                            category={(True,True):'both',(True,False):'correct_only',(False,True):'opposite_only',(False,False):'neither'}
                            wrist_locations[category[bool(near_correct),bool(near_opposite)]]+=1
                            ident=(int(tick),p,wrist)
                            measurements[ident].append((matrices[view,int(tick)],point))
                            ideal_rays[ident].append((matrices[view,int(tick)],xy[p,idx]))
                            world=data['joint_positions_world'][i,p]
                            shoulder,elbow=[names.index(wrist.replace('wrist',joint)) for joint in ('shoulder','elbow')]
                            length=np.linalg.norm(world[shoulder]-world[elbow])+np.linalg.norm(world[elbow]-world[idx])
                            targets[ident]=(world[idx],float(length))
                        if point is not None and np.linalg.norm(xy[p,idx]-point)<=.25*lengths[p]:
                            by_size[n]['localized_wrists']+=1
                            wrist_counts[group+'_localized']+=1
                            wrist_views[int(tick),p,wrist]+=1
                overlay.setdefault(str(tick),{})[view]=[
                    {k:[round(x,2),round(y,2)] for k,(x,y) in pose.items()} for pose in poses]
    if observations:
        for tick,world in references.items():
            for a,b in combinations(('front','side','diagonal','low','orbit'),2):
                first,left_truth=observations[a,tick]
                second,right_truth=observations[b,tick]
                cameras=[matrices[a,tick],matrices[b,tick]]
                # Freeze the associations before looking up their reference identities.
                associations=associate(first,second,cameras)
                row=dict(scene=scene.name,tick=tick,views=[a,b],people=n,
                         matchable=len(set(left_truth.values()) & set(right_truth.values())),
                         proposed=len(associations),correct=0,recovered_wrists=0,errors_m=[],opposite_errors_m=[])
                for i,j in associations:
                    same=i in left_truth and left_truth[i]==right_truth.get(j)
                    row['correct']+=int(same)
                    for wrist in ('left_wrist','right_wrist'):
                        if wrist not in first[i] or wrist not in second[j]:continue
                        estimate=intersect(cameras,[first[i][wrist],second[j][wrist]])
                        if estimate is None:continue
                        row['recovered_wrists']+=1
                        if same:
                            opposite='left_wrist' if wrist=='right_wrist' else 'right_wrist'
                            row['opposite_errors_m'].append(float(np.linalg.norm(estimate-world[left_truth[i],names.index(opposite)])))
                            row['errors_m'].append(float(np.linalg.norm(estimate-world[left_truth[i],names.index(wrist)])))
                pair_results.append(row)
    for ident,samples in measurements.items():
        if len(samples)<2:continue
        position=triangulate(samples)
        target,length=targets[ident]
        error=None if position is None else float(np.linalg.norm(position-target))
        control=triangulate(ideal_rays[ident])
        assert control is not None
        control_error=float(np.linalg.norm(control-target))
        assert control_error<.001
        tick,p,wrist=ident
        fusion_rows.append(dict(scene=scene.name,tick=tick,track=report['tracks'][p]['id'],joint=wrist,views=len(samples),
                                recovered_m=None if position is None else position.tolist(),reference_m=target.tolist(),
                                error_m=error,arm_length_m=length,reference_ray_error_m=control_error))
    view_support[n].update(person_times=n*len(data_ticks),matched_in_one_or_more=len(torso_views),
                           matched_in_two_or_more=sum(v>=2 for v in torso_views.values()),
                           wrist_times=2*n*len(data_ticks),wrist_correct_in_one_or_more=len(wrist_views),
                           wrist_correct_in_two_or_more=sum(v>=2 for v in wrist_views.values()))
    overlay_prefix=('shared-' if shared else '640-' if double else '')+prefix
    (site/scene.name).mkdir(parents=True,exist_ok=True)
    (site/scene.name/(overlay_prefix+'pose-estimates.json')).write_text(json.dumps(overlay,separators=(',',':'))+'\n')
result=dict(method=pred['method'],model_sha256=pred['model_sha256'],predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
            matching='Per image, one-to-one assignment with at least three torso joints and mean 2D error <=0.5 projected torso lengths. This scores localization, not persistent identity.',
            wrist='Within 0.25 projected torso lengths of the correct side after torso assignment; all reference wrists form denominator.',
            by_size=by_size,by_view=by_view,wrists=wrist_counts,view_support_with_reference_assignment=view_support)
assert sum(c['images'] for c in by_size.values())==(40 if transfer else 80 if double else 240)
assert sum(c['reference_people'] for c in by_size.values())==(240 if transfer else 800 if double else 1120)
if double and grid=='--rgb-grid':
    result['wrist_locations']=dict(wrist_locations)
    assert wrist_locations['correct_only']+wrist_locations['both']==sum(c['localized_wrists'] for c in by_size.values())
    pair_totals={key:sum(r[key] for r in pair_results) for key in ('people','matchable','proposed','correct','recovered_wrists')}
    paired_errors=[e for r in pair_results for e in r['errors_m']]
    opposite_errors=[e for r in pair_results for e in r['opposite_errors_m']]
    assert len(opposite_errors)==len(paired_errors)
    assert len(pair_results)==(80 if transfer else 160) and pair_totals['correct']<=pair_totals['matchable']
    result['pair_association']=dict(**pair_totals,correct_track_wrists=len(paired_errors),
        median_error_m_correct_tracks=float(np.median(paired_errors)) if paired_errors else None,
        median_error_m_opposite_wrist=float(np.median(opposite_errors)) if opposite_errors else None,
        method='All ten camera pairs, counted independently per instant. Match three or more shared torso landmarks with positive depth and mean reprojection error <=3 px. One-to-one assignment per camera pair. Identities used only for scoring.')
    (site/(overlay_prefix+'pair-association.json')).write_text(json.dumps(pair_results,indent=2)+'\n')
    errors=[r['error_m'] for r in fusion_rows if r['error_m'] is not None]
    relative=[r['error_m']/r['arm_length_m'] for r in fusion_rows if r['error_m'] is not None]
    result['wrist_fusion']=dict(method='Reference torso assignment, exact cameras, all available same-side wrist rays, unweighted DLT, positive depth required.',
                                wrist_times=sum(c["wrist_times"] for c in view_support.values()),with_two_rays=len(fusion_rows),finite_positive_depth=len(errors),
                                max_reference_ray_error_m=max((r['reference_ray_error_m'] for r in fusion_rows),default=None),
                                median_error_m=float(np.median(errors)) if errors else None,
                                p90_error_m=float(np.percentile(errors,90)) if errors else None,
                                median_error_arm_lengths=float(np.median(relative)) if errors else None)
    (site/(overlay_prefix+'wrist-fusion.json')).write_text(json.dumps(fusion_rows,indent=2)+'\n')
(site/(overlay_prefix+'pose-scores.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
