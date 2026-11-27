"""Disjoint named-joint composition: one timeline, no recorded-motion splicing."""
from __future__ import annotations
import copy, math
import joint_timeline as jt
import lower_reference as lower
import combined_reference as upper
DURATION = 14.0
RATES = (('1000hz', .001), ('2000hz', .0005))

def extend_neutral_tail(plan, duration):
    """Extend a finished neutral target without moving any existing knot/hold."""
    p=jt.validate(plan)
    jt.require(jt.finite(duration) and duration>=p['duration_s'], 'Tail extension cannot shorten/retime a phrase')
    if duration==p['duration_s']: return p
    for track in p['tracks'].values():
        jt.require(track['knots'][-1][1]==0., 'Only a finished neutral tail can be extended')
        track['knots'].append([float(duration),0.])
    p['duration_s']=float(duration)
    return jt.validate(p)

def references():
    components=upper.references(); bend=lower.recipe()
    full_bend=extend_neutral_tail(bend,DURATION)
    return {'bend_regression':bend,
            'upper_left':components['left_lead_turn'],
            'upper_right':components['right_lead_turn'],
            'whole_left':upper.compose('left_leading_whole_body',components['left_lead_turn'],full_bend),
            'whole_right':upper.compose('right_leading_whole_body',components['right_lead_turn'],full_bend)}

def plan_trials():
    rows=[]
    for recipe,group in [('bend_regression','regression'),('upper_left','transfer'),('upper_right','transfer'),
                         ('whole_left','combined'),('whole_right','combined')]:
        for suffix,dt in RATES:
            rows.append({'label':recipe+'_'+suffix,'reference':recipe,'group':group,
                         'timestep_s':dt,'duration_s':12. if group=='regression' else DURATION,
                         'baseline_label':'balance_bend_'+suffix if group=='regression' else None})
    return rows

def bind_all(r, mapping, nq, neutral):
    result={}
    for name,plan in references().items():
        anchors=lower.ANCHORS if name=='bend_regression' or name.startswith('whole_') else ()
        result[name]=jt.BoundTimeline(r.rig,r.profile,mapping,r.pp,nq,neutral,plan,anchor_frames=anchors)
    return result

def verify_components(r, refs, preceding_upper, preceding_lower):
    """Byte-value equality of component tracks; world displacement is deliberately new."""
    p=references()
    jt.require(p['bend_regression']==preceding_lower['plan']['references']['bend_rise'],'Bend component changed')
    for side in ('left','right'):
        original=preceding_upper['plan']['references'][side+'_lead_turn']
        jt.require(p['upper_'+side]==original,'Upper-body component changed')
        full=p['whole_'+side]['tracks']
        for name,track in original['tracks'].items(): jt.require(full[name]==track,'Upper track was retimed')
        for name,track in p['bend_regression']['tracks'].items():
            expected=copy.deepcopy(track);expected['knots'].append([DURATION,0.])
            jt.require(full[name]==expected,'Leg track changed rather than extending neutral tail')
    maxima={'root_translation_m':0.,'lower_local_rotation_component':0.,'upper_local_rotation_component':0.,'foot_anchor_m':0.}
    for i in range(1401):
        t=i/100.;bend=refs['bend_regression'].person_at(min(t,12.))
        for side in ('left','right'):
            whole=refs['whole_'+side].person_at(t);up=refs['upper_'+side].person_at(t)
            maxima['root_translation_m']=max(maxima['root_translation_m'],math.dist(whole['root_position'],bend['root_position']))
            for j in p['bend_regression']['tracks']:
                maxima['lower_local_rotation_component']=max(maxima['lower_local_rotation_component'],*(abs(a-b) for a,b in zip(whole['local_rotations'][j],bend['local_rotations'][j])))
            for j in p['upper_'+side]['tracks']:
                maxima['upper_local_rotation_component']=max(maxima['upper_local_rotation_component'],*(abs(a-b) for a,b in zip(whole['local_rotations'][j],up['local_rotations'][j])))
            xyz,_=r.rig.forward(whole['local_rotations'],whole['root_position'])
            for j,pos in refs['whole_'+side].specification()['root_placement']['initial_frame_anchors_m'].items():
                maxima['foot_anchor_m']=max(maxima['foot_anchor_m'],math.dist(xyz[j],pos))
    jt.require(all(v<1e-9 for v in maxima.values()), 'Component/anchor discrepancy')
    return {'status':'WHOLE_BODY_COMPONENT_TARGETS_PRESERVED','sample_pairs':2802,
            'maxima':maxima,'leg_knots_retimed':False,'upper_knots_retimed':False,
            'lower_tail_extension_s':2.,'physical_root_commanded':False}

def verify_mirrors(r, refs):
    reports={}
    for group in ('upper','whole'):
        distance=angle=0.
        for i in range(1401):
            a=refs[group+'_left'].person_at(i/100.);b=refs[group+'_right'].person_at(i/100.)
            d,q,_,_=r.compare.compare_pose(r.rig,a,b,reflect=True)
            distance=max(distance,d);angle=max(angle,q)
        jt.require(distance<1e-12 and angle<1e-8,'Desired mirrored references disagree')
        reports[group]={'samples':1401,'maximum_joint_position_difference_m':distance,'maximum_world_orientation_difference_deg':angle}
    return {'status':'WHOLE_BODY_TARGET_MIRRORS_VERIFIED','groups':reports,
            'scope':'Desired target geometry only; all physical trials execute independently.'}


def verify_upper_binding(reference, historical):
    """Check retained Step45 metadata at the explicit pre-anchor-schema boundary.

    Step46 added root_placement to every bound timeline. For this unchanged
    upper-only phrase it must declare empty anchors, not move the desired root.
    All six historical descriptor fields remain exactly equal.
    """
    current=reference.specification()
    jt.require(set(current)==set(historical)|{'root_placement'} and 'root_placement' not in historical,
               'Unexpected historical upper-reference descriptor schema')
    jt.require({k:current[k] for k in historical}==historical,'Upper reference changed')
    root=current['root_placement']
    jt.require(root['initial_frame_anchors_m']=={} and root['physical_root_actuated'] is False,
               'Upper-only reference acquired root anchors/actuation')
    return {'historical_descriptor_fields_equal':True,'new_metadata':'Explicit empty reference-root anchor declaration',
            'reference_motion_changed':False}
