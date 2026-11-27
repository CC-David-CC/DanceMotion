#!/usr/bin/env python3
"""Shallow two-foot bend/rise through the existing controller and native runner."""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPLACEMENT='tools/mujoco_step44/joint_timeline.py'
SCHEMA='dancemotion.shallow_lower_body_experiment.v1'
TRIALS=(('upper_reference_1000hz','upper_reference',.001,14.),
        ('bend_rise_1000hz','bend_rise',.001,12.),
        ('bend_rise_2000hz','bend_rise',.0005,12.))


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(raw):return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:
            require(k not in out,'Duplicate JSON key: '+k);out[k]=v
        return out
    def bad(x):raise ValueError('Nonfinite JSON: '+x)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)


def ordinary(root,relative):
    p=Path(relative);require(not p.is_absolute() and p.parts and '..' not in p.parts,'Expected project-relative path')
    q=Path(root);require(not q.is_symlink(),'Symlink root refused')
    for part in p.parts:
        q/=part;require(not q.is_symlink(),'Symlink path refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve());return q


def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and all(c.isascii() and (c.isalnum() or c in '_-.') for c in name),'Unsafe output name')
    return name


def package_check():
    raw=ordinary(HERE,'SHA256SUMS.json').read_bytes();m=strict_json(raw)
    require(m['schema']=='dancemotion.package_hashes.v1','Wrong package manifest')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.sh','.md') and p.name!='SHA256SUMS.json'}
    require(actual==set(m['files']),'Package coverage changed')
    snap={str(HERE/'SHA256SUMS.json'):raw}
    for rel,h in m['files'].items():
        p=ordinary(HERE,rel);b=p.read_bytes();require(digest(b)==h,'Package changed: '+rel);snap[str(p)]=b
    return snap


def checkpoint(root,installed=True,recordings=True):
    """Immediate accepted receipt, explicit single-file source transition.

    Native execution always verifies every historical input and the full new
    baseline trace. Contract/preflight tests may omit reading historical .gz
    recordings which are not part of the supplied assistant snapshot. That path
    never runs the engine or publishes a physical result.
    """
    snapshots=package_check();m=strict_json((HERE/'placement_manifest.json').read_bytes())
    require(set(m['files'])=={REPLACEMENT},'Unexpected replacement scope')
    def read(rel):
        p=ordinary(root,rel);b=p.read_bytes();snapshots[str(p)]=b;return b
    raw=read('data/mujoco_step45/report.json')
    require(digest(raw)==m['accepted_step45_report_sha256'],'Different Step45 checkpoint')
    report=strict_json(raw)
    require(report.get('status')=='MOVING_TARGET_EXPERIMENT_COMPLETE' and report.get('motion_status')=='BOUNDED_UPPER_BODY_COORDINATION_ESTABLISHED' and report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED' and report.get('inputs_unchanged') is True and report.get('outcome',{}).get('passed') is True,'Need completed passing Step45')
    require(report['selected_response']=='tau5ms','Contact selection changed')
    for rel,sha in report['input_sha256'].items():
        if rel==REPLACEMENT:
            require(sha==m['files'][rel]['before_sha256'],'Reference ancestor changed')
            sha=m['files'][rel]['after_sha256' if installed else 'before_sha256']
        if not recordings and rel.endswith('.jsonl.gz'):continue
        require(digest(read(rel))==sha,'Accepted input changed: '+rel)
    require(REPLACEMENT in report['input_sha256'],'Timeline absent from accepted receipt')
    require(report['model_file']=='actuated_model.xml','Unexpected model filename')
    xml=read('data/mujoco_step45/actuated_model.xml')
    require(digest(xml)==report['model_sha256']==m['model_sha256'],'Physical model changed')
    candidates=[t for t in report['trials'] if t['label']=='left_lead_turn_1000hz']
    require(len(candidates)==1 and candidates[0]['completed'] and candidates[0]['motion_verdict']['passed'],'Missing accepted upper-body baseline')
    baseline=candidates[0];valid_name(baseline['canonical_file'])
    canonical=read('data/mujoco_step45/'+baseline['canonical_file']) if recordings else None
    if recordings:require(digest(canonical)==baseline['canonical_sha256'],'Accepted upper-body recording changed')
    return report,baseline,canonical,xml,snapshots


def bind_shared(root,reference_dir=None):
    path=root/'tools/mujoco_step45';old=sys.modules.get('combined_study')
    require(old is None or Path(old.__file__).resolve()==path/'combined_study.py','Conflicting combined-study module')
    sys.path.insert(0,str(path));combined=importlib.import_module('combined_study')
    jt,tm,torso,previous,shared=combined.bind_shared(root,measurement_dir=reference_dir)
    return combined,jt,tm,torso,previous,shared


def plan_record(accepted,control,old_metrics):
    from lower_reference import recipe,ANCHORS,SETTLED_WINDOW,HOLD_WINDOW,RECOVERY_WINDOW
    from lower_metrics import LIMITS
    for k,v in old_metrics.NOMINAL_LIMITS.items():require(control.CRITERIA[k]==v,'Inherited numerical limit changed')
    return {'schema':SCHEMA,
        'references':{'upper_reference':copy.deepcopy(accepted['plan']['references']['left_lead_turn']),'bend_rise':recipe()},
        'reference_anchors':{'upper_reference':[],'bend_rise':list(ANCHORS)},
        'trial_plan':[{'label':n,'reference':r,'timestep_s':dt,'duration_s':d} for n,r,dt,d in TRIALS],
        'maximum_integration_steps':sum(round(d/dt) for _,_,dt,d in TRIALS),
        'numeric_joint_posture_contact_limits':copy.deepcopy(old_metrics.NOMINAL_LIMITS),
        'lower_body_observation_limits':dict(LIMITS),
        'lower_body_windows':{'settled':list(SETTLED_WINDOW),'bend_hold':list(HOLD_WINDOW),'recovery':list(RECOVERY_WINDOW)},
        'geometry':'15-degree +X hips, 30-degree -X knees, 15-degree +X ankles; solve one desired root translation from eight fixed foot frame origins.',
        'reference_root_translation_actuated':False,'controller_changed':False,'mechanics_changed':False,'integrator_changed':False,
        'automatic_retuning':False,'live_pose_correction':False,'upper_body_targets_during_bend':'Neutral parent-relative joint targets, not world locks',
        'support_claim':'Both feet geometrically near the floor plus measured aggregate support; individual foot loading is not measured.',
        'success':'Accepted upper-body baseline reproduces; both new timestep trials pass all inherited and additional lower-body requirements.'}


def native_support_probe(mj,np,model,mapping,rig,profile,pp,reference,bridge,geoms,ground):
    """Native pose/axis/anchor checks on new temporary data, with zero integration."""
    from lower_metrics import observed_pose,MARKERS
    from lower_reference import ANCHORS
    samples=[];initial=None;max_error=0.
    for t in (0.,1.,2.5,4.,5.,6.,7.5,9.,12.):
        person=reference.person_at(t);xyz,quat=rig.forward(person['local_rotations'],person['root_position'])
        data=mj.MjData(model);data.qpos[:]=reference(t)
        before=data.qpos.copy();mj.mj_kinematics(model,data)
        require(np.array_equal(before,data.qpos) and data.time==0.,'Kinematics changed probe state/time')
        bridge.compare_world((xyz,quat),bridge.read_world(data,mapping),'lower-target@'+str(t))
        error=ground.compiled_geometry_audit(mj,np,model,data,geoms,(xyz,quat),bridge)
        max_error=max(max_error,error)
        got=observed_pose(rig,person)
        for name,(frame,local) in MARKERS.items():
            bid=mapping[frame]['body_id'];native=data.xpos[bid]+np.asarray(data.xmat[bid]).reshape(3,3)@np.asarray(local)
            require(math.dist(native,got['markers_world_m'][name])<=1e-9,'Native sole landmark mismatch')
        positions={j:tuple(float(v) for v in data.xpos[mapping[j]['body_id']]) for j in ANCHORS}
        if initial is None:initial=positions
        drift=max(math.dist(positions[j],initial[j]) for j in positions)
        require(drift<=1e-9,'Native desired feet moved')
        samples.append({'time_s':t,'pelvis_position_m':list(person['root_position']),'maximum_foot_frame_displacement_m':drift})
    print('LOWER_BODY_REFERENCE_NATIVE_VERIFIED cases=9 simulation_steps=0',flush=True)
    return {'status':'LOWER_BODY_REFERENCE_NATIVE_VERIFIED','cases':samples,'maximum_compiled_geometry_error_m':max_error,
            'simulation_steps':0,'meaning':'Pose/axis/placement probes only; no state assignments occur inside physical trials.'}


def overall_outcome(trials):
    by={t['label']:t for t in trials}
    require(len(by)==len(trials) and set(by)=={r[0] for r in TRIALS},'Missing/duplicate planned trial')
    require(by['upper_reference_1000hz']['completed'] and by['upper_reference_1000hz']['motion_verdict']['passed'],'Upper-body baseline failed')
    selected=[by[n] for n,r,_,_ in TRIALS if r=='bend_rise']
    good=all(t['completed'] and t['motion_verdict']['passed'] for t in selected)
    return {'status':'BOUNDED_LOWER_BODY_MOTION_ESTABLISHED' if good else 'LOWER_BODY_MOTION_NOT_ESTABLISHED',
            'passed':good,'timestep_passes':{str(round(1/t['timestep_s'])):bool(t['completed'] and t['motion_verdict']['passed']) for t in selected},
            'failed_trials':[t['label'] for t in selected if not(t['completed'] and t['motion_verdict']['passed'])],
            'meaning':'One shallow two-foot bend and rise at two timesteps; not general squatting, gait or a human biomechanical model.'}


def run(args):
    start=time.monotonic();rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    valid_name(args.output_name);out=ordinary(root,'data/'+args.output_name)
    require(not out.exists(),'Output exists; preserve it and choose a fresh name')
    print('STEP46_BIND_ACCEPTED_UPPER_BODY_CHECKPOINT',flush=True)
    accepted,baseline,baseline_raw,xml_raw,snapshots=checkpoint(root)
    combined,jt,tm,torso,previous,shared=bind_shared(root)
    import lower_reference as lower
    import lower_metrics as lm
    old_ref,old_metrics,response,q37,context,prior,selected,policy,selected_xml,original_xml,more=shared
    snapshots.update(more)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml_raw==selected_xml.encode() and control.channels_for(profile)==accepted['controller_channels'],'Body/controller changed')
    require(control.CRITERIA==prior['plan']['controller_criteria'],'Physical limits changed')
    require(q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)==policy,'Collision policy changed')
    response.verify_xml_delta(original_xml,xml_raw.decode(),policy,.005)
    old_rows=previous.canonical_rows(baseline_raw,baseline,rig)
    plan=plan_record(accepted,control,old_metrics);bridge.ensure_unchanged(snapshots);out.mkdir()
    try:
        bridge.save_json_new(out/'plan.json',plan);bridge.write_new(out/'actuated_model.xml',xml_raw);bridge.save_json_new(out/'collision_policy.json',policy)
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        base=mj.MjModel.from_xml_string(base_xml);old_model=mj.MjModel.from_xml_string(original_xml);model=mj.MjModel.from_xml_string(xml_raw.decode())
        response.verify_native(mj,np,model,old_model,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge);channels=control.channels_for(profile)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        print('STEP46_MODEL_BOUND unchanged_body controller integrator free_root=6',flush=True)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        refs={n:jt.BoundTimeline(rig,profile,mapping,pp,model.nq,nominal,p,anchor_frames=plan['reference_anchors'][n]) for n,p in plan['references'].items()}
        geometry={'upper_reference':jt.geometry(refs['upper_reference'],geoms,upper,surface,policy),
                  'bend_rise':lower.geometry(refs['bend_rise'],geoms,upper,surface,policy)}
        bridge.save_json_new(out/'target_geometry.json',geometry)
        probe=native_support_probe(mj,np,model,mapping,rig,profile,pp,refs['bend_rise'],bridge,geoms,ground)
        bridge.save_json_new(out/'lower_body_probe.json',probe)
        print('STEP46_SUPPORT_CONSISTENT_TARGET_VERIFIED',flush=True)
        trials=[];rows_by={};reproduction=None
        for label,recipe,dt,duration in TRIALS:
            if recipe=='bend_rise':require(reproduction and reproduction['passed'],'Reproduce upper-body baseline first')
            trial_model=mj.MjModel.from_xml_string(xml_raw.decode());response.verify_native(mj,np,trial_model,old_model,.005)
            tb,tf=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels);trial_model.opt.timestep=dt
            observer=observer_mod.ContactObserver(mj,np,trial_model,int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor')),policy['enabled_pairs'])
            reference=jt.BoundTimeline(rig,profile,mapping,pp,trial_model.nq,nominal,plan['references'][recipe],anchor_frames=plan['reference_anchors'][recipe])
            require(reference.specification()['timeline']['duration_s']==duration,'Reference clock changed')
            print(f'STEP46_RUN {label} continuous_duration={duration:g}s dt={dt:g}',flush=True)
            trial=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,nominal,reference,label,duration,True,out,check_fall=True,contact_observer=observer)
            trial['reference']=reference.specification()
            trial['independent_clearance']=q37.audit_canonical(out,trial,rig,upper,surface,policy,bridge)
            relative=tm.relative_probe(reference) if recipe=='upper_reference' else None
            trial['motion_metrics']=tm.analyze(mj,np,trial_model,out,trial,reference,tb,mapping,bridge,relative)
            trial['motion_verdict']=tm.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,old_metrics.NOMINAL_LIMITS,relative)
            if recipe=='bend_rise':
                trial['lower_body_metrics']=lm.analyze(out,trial,reference,bridge)
                trial['lower_body_verdict']=lm.verdict(trial,trial['lower_body_metrics'],reference)
                trial['motion_verdict']['checks'].update(trial['lower_body_verdict']['checks'])
                checks=trial['motion_verdict']['checks'];passed=all(checks.values())
                trial['motion_verdict'].update(passed=passed,status='BOUNDED_JOINT_MOTION_ESTABLISHED' if passed else 'JOINT_MOTION_NOT_ESTABLISHED',failed_checks=[k for k,v in checks.items() if not v])
            rows_by[label]=previous.canonical_rows((out/trial['canonical_file']).read_bytes(),trial,rig)
            trials.append(trial);bridge.save_json_new(out/(label+'_evaluation.json'),trial)
            print('STEP46_RECORDED',label,trial['motion_verdict']['status'],'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
            if recipe=='upper_reference':
                reproduction=combined.compare_component(baseline,trial,old_rows,rows_by[label],rig,previous)
                bridge.save_json_new(out/'baseline_reproduction.json',reproduction)
                require(reproduction['passed'],'Accepted upper-body baseline not reproduced; stopping before leg trials')
                print('STEP46_UPPER_BODY_BASELINE_REPRODUCED',flush=True)
        comparison=previous.compare_trajectories(rig,rows_by['bend_rise_1000hz'],rows_by['bend_rise_2000hz'])
        comparison['both_trials_completed']=all(t['completed'] for t in trials if t['label'].startswith('bend_rise_'))
        comparison['covers_full_declared_schedule']=comparison['both_trials_completed'] and comparison['complete_clock_coverage'] and comparison['common_samples']==1201
        bridge.save_json_new(out/'timestep_comparison.json',comparison)
        response.verify_recorded_outputs(bridge,out,trials);bridge.ensure_unchanged(snapshots);outcome=overall_outcome(trials)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'LOWER_BODY_MOTION_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':outcome['status'],'outcome':outcome,
                'mujoco_version':mj.__version__,'model_file':'actuated_model.xml','model_sha256':digest(xml_raw),'selected_response':'tau5ms',
                'controller':control.PROFILE,'controller_channels':channels,'plan':plan,'baseline_reproduction':reproduction,
                'reference_geometry':geometry,'lower_body_probe':probe,'trials':trials,'timestep_comparison':comparison,
                'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
                'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:digest(b) for p,b in snapshots.items()},
                'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('LOWER_BODY_MOTION_EXPERIMENT_COMPLETE',flush=True);print(outcome['status'],flush=True);print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:bridge.save_json_new(out/'failure.json',{'status':'LOWER_BODY_MOTION_EXECUTION_FAILED','error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception:pass
        raise


def limitations():
    return ['One shallow 30-degree two-knee bend/rise; not a deep squat, single-leg stance, stepping or general balance.',
            'Neutral upper-body joint targets; no combination with the accepted arm/torso phrase yet.',
            'Reference root placement solves geometric anchors only; native root has no motor and is never reset during movement.',
            'Existing engineering inertias, joint ranges, attachment exclusions, soft contacts and mechanical sole proxies remain.',
            'Both feet near the plane and aggregate support do not establish per-foot load sharing or force balance.',
            'Fixed-axis scalar target curves; no multi-axis blending, retuning, external support, state repair or automatic recovery.',
            'Lower observations cover recorded integration states; independent capsule audit uses 100 Hz canonical recordings.',
            'Two timesteps are a sensitivity check, not continuous-time collision certification or convergence proof.',
            'No rendering, camera capture, multiple people, training or human anatomical calibration.']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--output-name',default='mujoco_step46')
    try:run(p.parse_args())
    except Exception as error:
        print('STEP46_STOP:',error,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
