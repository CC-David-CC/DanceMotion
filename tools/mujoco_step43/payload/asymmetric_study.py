#!/usr/bin/env python3
"""Step 42: matched one-arm trials through the accepted timed-target runner.

Only reference participation changes. No new controller/integrator, physical
model edits, forced pose recovery, automatic tuning, rendering or training.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCHEMA = 'dancemotion.bounded_asymmetric_arm_experiment.v1'
TRIALS = (('symmetric_reference_1000hz', ('left','right'), .001),
          ('left_arm_1000hz', ('left',), .001),
          ('left_arm_2000hz', ('left',), .0005),
          ('right_arm_1000hz', ('right',), .001),
          ('right_arm_2000hz', ('right',), .0005))
DURATION = 12.0
REPRODUCTION = {'position_tolerance_m':1e-4, 'orientation_tolerance_deg':.001,
                'gap_tolerance_m':5e-5, 'tracking_metric_tolerance_deg':.001}


def require(condition, message):
    if not condition: raise ValueError(message)


def digest(raw): return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: '+key)
            result[key] = value
        return result
    def bad(value): raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def ordinary(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and p.parts and '..' not in p.parts,
            'Expected project-relative path')
    q = Path(root)
    for part in p.parts:
        q /= part
        require(not q.is_symlink(), 'Symlink refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve())
    return q


def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in name),
            'Unsafe output/trial name')
    return name


def checkpoint(root, expected='after'):
    """Verify actual accepted bytes and an explicit two-file source transition.

    'before' is used only by installation preflight. Native execution always
    requires 'after'. No older receipt is edited to describe newer code.
    """
    require(expected in ('before','after'), 'Unknown installation state')
    snapshots = {}
    def read(rel):
        p = ordinary(root,rel); raw = p.read_bytes(); snapshots[str(p)] = raw
        return raw
    manifest_raw = (HERE/'reference_manifest.json').read_bytes()
    manifest = strict_json(manifest_raw)
    snapshots[str(HERE/'reference_manifest.json')] = manifest_raw
    transitions = manifest['files']
    require(set(transitions) == {'tools/mujoco_step38/arm_reference.py',
                                'tools/mujoco_step38/motion_measurements.py'}, 'Unexpected transition scope')
    raw = read('data/mujoco_step38/report.json')
    require(digest(raw) == manifest['accepted_step38_report_sha256'], 'Different Step 38 checkpoint')
    report = strict_json(raw)
    require(report.get('status')=='MOVING_TARGET_EXPERIMENT_COMPLETE' and
            report.get('motion_status')=='BOUNDED_ARM_MOTION_ESTABLISHED' and
            report.get('inputs_unchanged') is True and
            report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED', 'Need accepted Step 38 report')
    require(report['selected_response']=='tau5ms', 'Contact selection changed')
    require(report['model_file']=='actuated_model.xml', 'Unexpected accepted model path')
    for rel, old_sha in report['input_sha256'].items():
        raw = read(rel)
        if rel in transitions:
            item = transitions[rel]
            require(old_sha==item['before_sha256'], 'Reference ancestor changed: '+rel)
            wanted = item[expected+'_sha256']
        else: wanted = old_sha
        require(digest(raw)==wanted, 'Checkpoint input changed: '+rel)
    xml_raw = read('data/mujoco_step38/actuated_model.xml')
    require(digest(xml_raw)==report['model_sha256']==manifest['model_sha256'], 'Accepted physical model changed')
    baseline = [t for t in report['trials'] if t['label']=='arm_motion_1000hz']
    require(len(baseline)==1 and baseline[0]['completed'] and baseline[0]['motion_verdict']['passed'],
            'Missing passing symmetric movement baseline')
    baseline = baseline[0]
    valid_name(baseline['canonical_file'])
    canonical_raw = read('data/mujoco_step38/'+baseline['canonical_file'])
    require(digest(canonical_raw)==baseline['canonical_sha256'], 'Accepted canonical baseline changed')
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.sh','.md'):
            require(not p.is_symlink(), 'Package symlink refused'); snapshots[str(p)] = p.read_bytes()
    return report, baseline, canonical_raw, xml_raw, snapshots


def bind_shared(root):
    """Import the installed reference, scoring and existing physical execution path."""
    base = root/'tools/mujoco_step38'
    for name in ('arm_reference','motion_measurements','moving_target_study'):
        old = sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve()==base/(name+'.py'), 'Conflicting module '+name)
    sys.path.insert(0,str(base))
    ref = importlib.import_module('arm_reference')
    metrics = importlib.import_module('motion_measurements')
    previous = importlib.import_module('moving_target_study')
    # This existing binder validates the 34..37B receipts and the unchanged runner.
    prior, selected, policy, selected_xml, original_xml, snapshots = previous.load_selection(root)
    response, q37, context = previous.bind_project(root,snapshots)
    return ref, metrics, response, q37, context, prior, selected, policy, selected_xml, original_xml, snapshots


def plan_record(control_criteria, ref, metrics):
    recipes = {name: ref.specification(sides) for name,sides in
               (('bilateral',('left','right')),('left_only',('left',)),('right_only',('right',)))}
    return {'schema':SCHEMA, 'duration_s':DURATION, 'selected_response':'tau5ms',
        'references':recipes,
        'trial_plan':[{'label':label,'active_sides':list(sides),'timestep_s':dt,'duration_s':DURATION}
                      for label,sides,dt in TRIALS],
        'maximum_integration_steps':sum(round(DURATION/dt) for _,_,dt in TRIALS),
        'criteria':{name:metrics.criteria_record(control_criteria,spec) for name,spec in recipes.items()},
        'baseline_reproduction':dict(REPRODUCTION),
        'mirror_comparison':'diagnostic only; measured at shared original canonical timestamps; never used to repair or average trials',
        'success':'All four independently simulated unilateral trials must pass; each side and timestep is reported separately',
        'controller_changed':False,'mechanics_changed':False,'automatic_retuning':False,
        'reference_amplitudes_or_clock_changed':False,'failed_physical_outcomes_retained':True}


def swap_side(name):
    if name.startswith('left_'): return 'right_'+name[5:]
    if name.startswith('right_'): return 'left_'+name[6:]
    return name


def quaternion_distance_deg(a,b):
    require(len(a)==len(b)==4 and all(math.isfinite(x) for x in (*a,*b)), 'Invalid comparison quaternion')
    na,nb=math.hypot(*a),math.hypot(*b)
    require(abs(na-1.)<1e-8 and abs(nb-1.)<1e-8, 'Nonunit comparison quaternion')
    a=tuple(x/na for x in a);b=tuple(x/nb for x in b)
    chord=min(math.dist(a,b),math.dist(a,tuple(-x for x in b)))
    return math.degrees(4*math.asin(min(1.,chord/2)))


def compare_pose(rig, first, second, reflect=False):
    """Compare geometry only. Reflection uses S=diag(-1,1,1), R' = S R S.

    A rotation quaternion reflects as (w,x,-y,-z), not by negating all angles.
    This function does not write into either recording or the physical state.
    """
    p,q=rig.forward(first['local_rotations'],first['root_position'])
    p2,q2=rig.forward(second['local_rotations'],second['root_position'])
    require(set(p)==set(p2)==set(q)==set(q2), 'Joint coverage differs')
    maximum=maximum_q=ss=0.;worst=None
    for name in rig.order:
        other=swap_side(name) if reflect else name
        xyz=(-p[name][0],p[name][1],p[name][2]) if reflect else p[name]
        quat=(q[name][0],q[name][1],-q[name][2],-q[name][3]) if reflect else q[name]
        error=math.dist(xyz,p2[other]); angle=quaternion_distance_deg(quat,q2[other])
        if error>maximum: maximum,worst=error,name
        maximum_q=max(maximum_q,angle);ss+=error*error
    return maximum,maximum_q,ss,worst


def canonical_rows(raw, trial, rig):
    require(digest(raw)==trial['canonical_sha256'], 'Canonical recording digest changed')
    rows=[strict_json(line) for line in gzip.decompress(raw).splitlines()]
    require(len(rows)==trial['canonical_samples'] and rows, 'Canonical coverage differs')
    previous=-1.;ident=None
    for row in rows:
        t=row['time_seconds'];person=row['person']
        require(isinstance(t,(int,float)) and not isinstance(t,bool) and math.isfinite(t) and t>previous,
                'Canonical clock invalid');previous=t
        require(set(person['local_rotations'])==set(rig.order), 'Incomplete canonical rotations')
        require(len(person['root_position'])==3 and all(math.isfinite(x) for x in person['root_position']),
                'Invalid root position')
        for q in person['local_rotations'].values(): quaternion_distance_deg(q,q)
        if ident is None:ident=person['id']
        require(person['id']==ident, 'Canonical identity changed')
    require(rows[0]['time_seconds']==0. and abs(rows[-1]['time_seconds']-trial['duration_s'])<1e-8,
            'Canonical endpoints differ from receipt')
    if trial['completed']:
        expected_intervals = round(trial['duration_s']*100)
        require(abs(expected_intervals/100.-trial['duration_s'])<1e-8 and
                len(rows)==expected_intervals+1 and all(abs(r['time_seconds']-i/100.)<1e-8 for i,r in enumerate(rows)),
                'Completed canonical clock is not the 100 Hz source schedule')
    else:
        # Only the cutoff endpoint may be off-grid. Preserve it, never manufacture a full clock.
        require(all(abs(r['time_seconds']-i/100.)<1e-8 for i,r in enumerate(rows[:-1])),
                'Partial canonical clock is not the source schedule')
    return rows


def compare_trajectories(rig,first,second,reflect=False):
    i=j=0;maximum=maximum_q=ss=0.;count=0;worst=None;last_t=None
    while i<len(first) and j<len(second):
        a,b=first[i],second[j];ta,tb=a['time_seconds'],b['time_seconds']
        if abs(ta-tb)<=1e-8:
            m,angle,s,name=compare_pose(rig,a['person'],b['person'],reflect)
            if m>maximum:maximum,worst=m,{'time_s':ta,'joint':name}
            maximum_q=max(maximum_q,angle);ss+=s;count+=1;last_t=ta;i+=1;j+=1
        elif ta<tb:i+=1
        else:j+=1
    require(count>0,'No shared canonical sample times')
    return {'common_samples':count,'first_samples':len(first),'second_samples':len(second),
        'complete_clock_coverage':count==len(first)==len(second),
        'common_last_time_s':last_t,'maximum_joint_position_difference_m':maximum,
        'rms_joint_position_difference_m':math.sqrt(ss/(count*len(rig.order))),
        'maximum_world_orientation_difference_deg':maximum_q,'worst_position_witness':worst,
        'reflection_applied_for_comparison_only':reflect,
        'meaning':'Sampled diagnostic, not a success gate, convergence proof, or continuous-time certification'}


def validate_reference_mirror(rig,neutral,ref):
    maximum=maximum_q=0.
    for i in range(1201):
        t=i/100.;left=ref.person_at(neutral,t,('left',));right=ref.person_at(neutral,t,('right',))
        m,a,_,_=compare_pose(rig,left,right,True);maximum=max(maximum,m);maximum_q=max(maximum_q,a)
    require(maximum<=1e-12 and maximum_q<=1e-8, 'Left/right desired curves are not true geometric mirrors')
    return {'status':'REFERENCE_REFLECTION_VERIFIED','samples':1201,
        'maximum_joint_position_difference_m':maximum,'maximum_orientation_difference_deg':maximum_q,
        'scope':'Desired canonical geometry only; actual dynamics are simulated separately'}


def compare_baseline(old,current,old_rows,new_rows,rig):
    pose=compare_trajectories(rig,old_rows,new_rows)
    gaps=abs(old['self_contact_observations']['minimum_gap_capped_m']-
             current['self_contact_observations']['minimum_gap_capped_m'])
    com=math.dist(old['final_com_m'],current['final_com_m'])
    errors=[];metrics_comparable=True
    for key in ('active_per_joint_rms_deg','tail_per_joint_rms_deg','peak_hold_reach_deg'):
        require(set(old['motion_metrics'][key])==set(current['motion_metrics'][key]),'Baseline metric scope changed')
        for j in old['motion_metrics'][key]:
            a,b=old['motion_metrics'][key][j],current['motion_metrics'][key][j]
            if a is None or b is None:metrics_comparable=False
            else:
                require(math.isfinite(a) and math.isfinite(b),'Nonfinite baseline metric')
                errors.append(abs(a-b))
    for key in ('maximum_joint_error_deg','maximum_root_tilt_deg'):
        errors.append(abs(old['motion_metrics'][key]-current['motion_metrics'][key]))
    checks={'both_complete':old['completed'] and current['completed'],
            'both_behavioral_passes':old['motion_verdict']['passed'] and current['motion_verdict']['passed'],
            'full_clock':pose['complete_clock_coverage'] and pose['common_samples']==1201,
            'all_sample_positions':pose['maximum_joint_position_difference_m']<=REPRODUCTION['position_tolerance_m'],
            'all_sample_orientations':pose['maximum_world_orientation_difference_deg']<=REPRODUCTION['orientation_tolerance_deg'],
            'final_com':com<=REPRODUCTION['position_tolerance_m'],
            'minimum_gap':gaps<=REPRODUCTION['gap_tolerance_m'],
            'tracking_metrics':metrics_comparable and max(errors)<=REPRODUCTION['tracking_metric_tolerance_deg']}
    return {'passed':all(checks.values()),'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
        'trajectory_comparison':pose,'minimum_gap_difference_m':gaps,'final_com_difference_m':com,
        'maximum_tracking_metric_difference_deg':max(errors) if metrics_comparable else None,
        'meaning':'Same symmetric 12-second target through unchanged controller and integrator; all recorded samples compared'}


def overall_outcome(trials):
    by={t['label']:t for t in trials}
    require(len(by)==len(trials) and set(by)=={t[0] for t in TRIALS},'Missing/duplicate experiment trial')
    sides={side:all(by[f'{side}_arm_{hz}hz']['motion_verdict']['passed'] for hz in (1000,2000))
           for side in ('left','right')}
    require(by['symmetric_reference_1000hz']['motion_verdict']['passed'], 'Baseline is not a behavioral pass')
    all_pass=all(sides.values())
    return {'status':'BOUNDED_ASYMMETRIC_ARM_MOTION_ESTABLISHED' if all_pass else 'ASYMMETRIC_ARM_MOTION_NOT_ESTABLISHED',
            'passed':all_pass,'side_passes':sides,
            'failed_trials':[t['label'] for t in trials if t['label']!='symmetric_reference_1000hz' and not t['motion_verdict']['passed']],
            'meaning':'Only these two one-arm phrases and tested timesteps; no general balance, gait or anatomical claim'}


def run(args):
    start=time.monotonic();root=Path(args.project).resolve();valid_name(args.output_name)
    out=ordinary(root,'data/'+args.output_name)
    require(not out.exists(),'Output exists; preserve it and use a new explicit output name')
    print('STEP42_BIND_ACCEPTED_MOVING_CHECKPOINT',flush=True)
    previous,baseline,baseline_raw,xml_raw,snapshots=checkpoint(root,'after')
    ref,metrics,response,q37,context,prior,selected,policy,selected_xml,original_xml,more=bind_shared(root)
    snapshots.update(more)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml_raw==selected_xml.encode(),'Step38 model differs from accepted 5 ms contact candidate')
    require(control.channels_for(profile)==previous['controller_channels'],'Controller gains or torque limits changed')
    require(control.CRITERIA==prior['plan']['controller_criteria'],'Inherited hold criteria changed')
    require(q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)==policy,
            'Collision policy differs from canonical body')
    response.verify_xml_delta(original_xml,xml_raw.decode(),policy,.005)
    old_rows=canonical_rows(baseline_raw,baseline,rig)
    plan=plan_record(control.CRITERIA,ref,metrics)
    bridge.ensure_unchanged(snapshots);out.mkdir()
    try:
        bridge.save_json_new(out/'plan.json',plan)
        bridge.write_new(out/'actuated_model.xml',xml_raw)
        bridge.save_json_new(out/'collision_policy.json',policy)
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        base=mj.MjModel.from_xml_string(base_xml);old_model=mj.MjModel.from_xml_string(original_xml)
        model=mj.MjModel.from_xml_string(xml_raw.decode())
        response.verify_native(mj,np,model,old_model,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge)
        channels=control.channels_for(profile)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        print('STEP42_MODEL_BOUND same_xml same_gains same_contacts free_root=6',flush=True)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,
                    rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001'
        nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        target_geometry={}
        for name,sides in (('bilateral',('left','right')),('left_only',('left',)),('right_only',('right',))):
            target_geometry[name]=ref.reference_geometry(nominal,rig,profile,pp,geoms,upper,surface,policy,sides)
        target_geometry['reflection']=validate_reference_mirror(rig,nominal,ref)
        bridge.save_json_new(out/'target_geometry.json',target_geometry)
        print('STEP42_REFERENCE_GEOMETRY_AND_MIRROR_VERIFIED',flush=True)
        trials=[];rows_by={};reproduction=None
        for label,sides,dt in TRIALS:
            trial_model=mj.MjModel.from_xml_string(xml_raw.decode())
            response.verify_native(mj,np,trial_model,old_model,.005)
            tb,tf=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels)
            trial_model.opt.timestep=dt
            observer=observer_mod.ContactObserver(mj,np,trial_model,
                        int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor')),policy['enabled_pairs'])
            reference=ref.ArmReference(rig,profile,mapping,pp,trial_model.nq,nominal,sides)
            print(f'STEP42_RUN {label} active_sides={",".join(sides)}',flush=True)
            t=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,nominal,
                           reference,label,DURATION,True,out,check_fall=True,contact_observer=observer)
            t['reference']=reference.specification()
            t['independent_clearance']=q37.audit_canonical(out,t,rig,upper,surface,policy,bridge)
            t['motion_metrics']=metrics.analyze_recording(mj,np,trial_model,out,t,reference,tb,mapping,bridge)
            t['motion_verdict']=metrics.moving_verdict(t,t['motion_metrics'],t['independent_clearance'],reference.specification())
            rows_by[label]=canonical_rows((out/t['canonical_file']).read_bytes(),t,rig)
            roots=[row['person']['root_position'] for row in rows_by[label]]
            t['sampled_root_motion']={'canonical_samples':len(roots),
                'lateral_x_displacement_range_m':[min(p[0]-roots[0][0] for p in roots),max(p[0]-roots[0][0] for p in roots)],
                'maximum_abs_lateral_x_displacement_m':max(abs(p[0]-roots[0][0]) for p in roots),
                'meaning':'Pelvis translation in canonical world X at saved samples; not a separate success gate'}
            trials.append(t)
            bridge.save_json_new(out/(label+'_evaluation.json'),t)
            print('STEP42_RECORDED',label,t['motion_verdict']['status'],
                  'failed='+','.join(t['motion_verdict']['failed_checks']),flush=True)
            if label=='symmetric_reference_1000hz':
                reproduction=compare_baseline(baseline,t,old_rows,rows_by[label],rig)
                bridge.save_json_new(out/'baseline_reproduction.json',reproduction)
                require(reproduction['passed'],'Symmetric baseline not reproduced; stop before asymmetric trials')
                print('STEP42_SYMMETRIC_BASELINE_REPRODUCED',flush=True)
        comparison={}
        for hz in (1000,2000):
            comparison[f'left_vs_mirrored_right_{hz}hz']=compare_trajectories(
                rig,rows_by[f'left_arm_{hz}hz'],rows_by[f'right_arm_{hz}hz'],True)
        for side in ('left','right'):
            comparison[f'{side}_timestep_comparison']=compare_trajectories(
                rig,rows_by[f'{side}_arm_1000hz'],rows_by[f'{side}_arm_2000hz'])
        bridge.save_json_new(out/'trajectory_comparisons.json',comparison)
        response.verify_recorded_outputs(bridge,out,trials)
        bridge.ensure_unchanged(snapshots)
        outcome=overall_outcome(trials)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
            'experiment_status':'ASYMMETRIC_ARM_EXPERIMENT_COMPLETE','actuation_status':native['status'],
            'motion_status':outcome['status'],'outcome':outcome,'mujoco_version':mj.__version__,
            'model_file':'actuated_model.xml','model_sha256':digest(xml_raw),'selected_response':'tau5ms',
            'controller':control.PROFILE,'controller_channels':channels,'plan':plan,
            'baseline_reproduction':reproduction,'reference_geometry':target_geometry,
            'trials':trials,'trajectory_comparisons':comparison,
            'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
            'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else str(Path(p).name):digest(b)
                            for p,b in snapshots.items()},
            'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('ASYMMETRIC_ARM_EXPERIMENT_COMPLETE',flush=True)
        print(result['motion_status'],flush=True)
        print('Side passes:',outcome['side_passes'],flush=True)
        print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:bridge.save_json_new(out/'failure.json',{'status':'ASYMMETRIC_ARM_EXECUTION_FAILED',
                    'error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception:pass
        raise


def limitations():
    return ['Two mirrored 12-second one-arm references, not arbitrary asymmetric movement or general balance.',
        'The commanded stationary arm is torque-controlled, not locked; global motion may follow root/torso sway.',
        'Original physical model, contact response, gains, torque bounds and numerical outcome limits are unchanged.',
        'Mirrored references are checked geometrically; measured dynamic left/right differences are diagnostic, not averaged away.',
        'Canonical comparisons use 100 Hz saved samples; native contact/tracking audit measures each integration state.',
        'Two timesteps and finite trials are not a convergence proof or continuous-time certificate.',
        'Inherited uncalibrated masses/joint limits, attachment exclusions and sole proxies remain.',
        'Position target only; no COM controller, desired-velocity/acceleration feedforward, learning or retuning.',
        'No root actuator, welded feet, external force, live pose resets or hidden recovery.',
        'Failed physical outcomes and partial trajectories remain recorded; completion is not behavioral success.',
        'No Blender export, multi-person physics, camera rendering or training in this step.']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='mujoco_step42')
    try:run(p.parse_args())
    except Exception as error:
        print('STEP42_STOP:',error,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
