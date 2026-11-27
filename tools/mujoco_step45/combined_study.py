#!/usr/bin/env python3
"""Step45: simultaneous torso turns and staggered arms on the accepted model.

Reuse Step44 named timelines/scoring and the original physical integration loop.
Only the observation precondition changes: unrelated arm tracks no longer make
relative chest/pelvis measurement invalid. No controller or geometry changes.
"""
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
REPLACEMENT='tools/mujoco_step44/timeline_metrics.py'
SCHEMA='dancemotion.combined_upper_body_experiment.v1'
TRIALS=(('arms_reference_1000hz','arms_reference',.001,14.),
        ('torso_reference_1000hz','torso_reference',.001,14.),
        ('left_lead_turn_1000hz','left_lead_turn',.001,14.),
        ('left_lead_turn_2000hz','left_lead_turn',.0005,14.),
        ('right_lead_turn_1000hz','right_lead_turn',.001,14.),
        ('right_lead_turn_2000hz','right_lead_turn',.0005,14.))


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(raw):return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            require(k not in result,'Duplicate JSON key: '+k);result[k]=v
        return result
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


def checkpoint(root, installed=True, recordings=True):
    """Accepted Step44 receipt plus one explicit shared-source transition.

    The original receipt/Step44 package manifest remain untouched. The new
    transition records the actual current scorer rather than pretending the old
    hash covers it. Dense traces are not prerequisites; both baseline canonical
    traces are required for native execution.
    """
    snapshots=package_check();m=strict_json((HERE/'measurement_manifest.json').read_bytes())
    require(set(m['files'])=={REPLACEMENT},'Unexpected replacement scope')
    def read(rel):
        p=ordinary(root,rel);raw=p.read_bytes();snapshots[str(p)]=raw;return raw
    raw=read('data/mujoco_step44/report.json')
    require(digest(raw)==m['accepted_step44_report_sha256'],'Different Step44 checkpoint')
    report=strict_json(raw)
    require(report.get('status')=='MOVING_TARGET_EXPERIMENT_COMPLETE' and report.get('motion_status')=='BOUNDED_TORSO_MOTION_ESTABLISHED' and report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED' and report.get('inputs_unchanged') is True and report.get('outcome',{}).get('passed') is True,'Need completed passing torso result')
    require(report.get('selected_response')=='tau5ms','Contact selection changed')
    for rel,sha in report['input_sha256'].items():
        if rel==REPLACEMENT:
            require(sha==m['files'][rel]['before_sha256'],'Scorer ancestor changed')
            sha=m['files'][rel]['after_sha256' if installed else 'before_sha256']
        require(digest(read(rel))==sha,'Accepted input changed: '+rel)
    require(REPLACEMENT in report['input_sha256'],'Scorer missing from accepted receipt')
    require(report['model_file']=='actuated_model.xml','Unexpected model path')
    xml=read('data/mujoco_step44/actuated_model.xml')
    require(digest(xml)==report['model_sha256']==m['model_sha256'],'Physical model changed')
    arms=strict_json(snapshots[str(root/'data/mujoco_step43/report.json')])
    require(arms['motion_status']=='BOUNDED_COORDINATED_ARM_MOTION_ESTABLISHED','Missing accepted arm schedule')
    baselines={}
    for label,receipt,folder,old_label in [
        ('arms_reference_1000hz',arms,'mujoco_step43','left_lead_1000hz'),
        ('torso_reference_1000hz',report,'mujoco_step44','torso_turn_1000hz')]:
        matches=[t for t in receipt['trials'] if t['label']==old_label]
        require(len(matches)==1 and matches[0]['completed'] and matches[0]['motion_verdict']['passed'],'Missing accepted component baseline: '+old_label)
        t=matches[0];valid_name(t['canonical_file'])
        raw=read('data/'+folder+'/'+t['canonical_file']) if recordings else None
        if raw is not None:require(digest(raw)==t['canonical_sha256'],'Component recording changed: '+old_label)
        baselines[label]=(t,raw)
    return report,baselines,xml,snapshots


def bind_shared(root, measurement_dir=None):
    # Candidate scoring can be staged for tests; production uses installed modules.
    directory=Path(measurement_dir or root/'tools/mujoco_step44').resolve()
    for name in ('joint_timeline','timeline_metrics','torso_study'):
        old=sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve()==directory/(name+'.py'),'Conflicting module: '+name)
    sys.path.insert(0,str(directory))
    jt=importlib.import_module('joint_timeline');tm=importlib.import_module('timeline_metrics');torso=importlib.import_module('torso_study')
    previous,shared=torso.bind_shared(root)
    return jt,tm,torso,previous,shared


def plan_record(control,old_metrics):
    from combined_reference import references
    for k,v in old_metrics.NOMINAL_LIMITS.items():require(control.CRITERIA[k]==v,'Inherited numeric limit changed: '+k)
    return {'schema':SCHEMA,'references':references(),
            'trial_plan':[{'label':n,'reference':r,'timestep_s':dt,'duration_s':d} for n,r,dt,d in TRIALS],
            'maximum_integration_steps':sum(round(d/dt) for _,_,dt,d in TRIALS),
            'numeric_limits':copy.deepcopy(old_metrics.NOMINAL_LIMITS),
            'reach_minimum_fraction':.75,
            'phase_scope':'Every controlled internal joint and chest/pelvis observation, per union of all track knots after initial 0.5 s.',
            'component_reproduction':{'position_tolerance_m':.0001,'orientation_tolerance_deg':.001,'gap_tolerance_m':.00005,'tracking_metric_tolerance_deg':.001},
            'success':'All four combined trials pass; both component baselines reproduce before they start.',
            'controller_changed':False,'mechanics_changed':False,'integrator_changed':False,
            'amplitudes_or_speeds_changed':False,'automatic_retuning':False,'between_phase_state_resets':False,
            'mirroring':'Right-leading reference reverses torso turn order as well as arm timing; actual trials are independent.'}


def compare_component(old,new,old_rows,new_rows,rig,previous):
    """Duration-derived reproduction, unlike the historical twelve-second helper."""
    pose=previous.compare_trajectories(rig,old_rows,new_rows)
    count=round(old['duration_s']*100)+1
    gap=abs(old['self_contact_observations']['minimum_gap_capped_m']-new['self_contact_observations']['minimum_gap_capped_m'])
    com=math.dist(old['final_com_m'],new['final_com_m']);errors=[];available=True
    for key in ('active_per_joint_rms_deg','tail_per_joint_rms_deg','peak_hold_reach_deg'):
        a,b=old['motion_metrics'][key],new['motion_metrics'][key]
        require(set(a)==set(b),'Component metric coverage changed')
        for j in a:
            if a[j] is None or b[j] is None:available=False
            else:
                require(math.isfinite(a[j]) and math.isfinite(b[j]),'Nonfinite baseline metric')
                errors.append(abs(a[j]-b[j]))
    for k in ('maximum_joint_error_deg','maximum_root_tilt_deg'):
        errors.append(abs(old['motion_metrics'][k]-new['motion_metrics'][k]))
    # Include the relative measurement for the torso baseline; it must not change.
    if old['motion_metrics'].get('relative_orientation') is not None:
        a=old['motion_metrics']['relative_orientation'];b=new['motion_metrics'].get('relative_orientation')
        require(b is not None,'Missing torso baseline observation')
        for k in ('active_rms_deg','recovery_rms_deg'):
            if a[k] is None or b[k] is None:available=False
            else:errors.append(abs(a[k]-b[k]))
    require(all(math.isfinite(v) for v in errors),'Nonfinite reproduction delta')
    checks={'both_complete':old['completed'] and new['completed'],
            'both_behavioral_passes':old['motion_verdict']['passed'] and new['motion_verdict']['passed'],
            'full_clock':pose['complete_clock_coverage'] and pose['common_samples']==count and abs(old['duration_s']-new['duration_s'])<1e-8,
            'all_sample_positions':pose['maximum_joint_position_difference_m']<=.0001,
            'all_sample_orientations':pose['maximum_world_orientation_difference_deg']<=.001,
            'final_com':com<=.0001,'minimum_gap':gap<=.00005,'tracking_metrics':available and max(errors)<=.001}
    return {'passed':all(checks.values()),'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
            'trajectory_comparison':pose,'minimum_gap_difference_m':gap,'final_com_difference_m':com,
            'maximum_tracking_metric_difference_deg':max(errors) if available else None,
            'meaning':'All recorded component states and shared measurements; no simulation or replay used as a replacement for the accepted recording.'}


def overall_outcome(trials):
    by={t['label']:t for t in trials}
    require(len(by)==len(trials) and set(by)=={x[0] for x in TRIALS},'Missing/duplicate declared trial')
    require(all(by[n]['completed'] and by[n]['motion_verdict']['passed'] for n,ref,_,_ in TRIALS if ref.endswith('_reference')),'Component baseline not passing')
    selected=[by[n] for n,ref,_,_ in TRIALS if not ref.endswith('_reference')]
    good=all(t['completed'] and t['motion_verdict']['passed'] for t in selected)
    return {'status':'BOUNDED_UPPER_BODY_COORDINATION_ESTABLISHED' if good else 'UPPER_BODY_COORDINATION_NOT_ESTABLISHED',
            'passed':good,'trial_passes':{t['label']:bool(t['completed'] and t['motion_verdict']['passed']) for t in selected},
            'failed_trials':[t['label'] for t in selected if not t['completed'] or not t['motion_verdict']['passed']],
            'meaning':'Two mirrored 14-second combined schedules at two timesteps on one engineering mannequin; not general choreography or balance.'}


def run(args):
    start=time.monotonic();root=Path(args.project).resolve();valid_name(args.output_name)
    out=ordinary(root,'data/'+args.output_name);require(not out.exists(),'Output exists; preserve it and choose a fresh name')
    print('STEP45_BIND_ACCEPTED_TORSO_CHECKPOINT',flush=True)
    accepted,baselines,xml_raw,snapshots=checkpoint(root)
    jt,tm,torso,previous,shared=bind_shared(root)
    from combined_reference import validate_mirror
    old_ref,old_metrics,response,q37,context,prior,selected,policy,selected_xml,original_xml,more=shared
    snapshots.update(more)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml_raw==selected_xml.encode() and control.channels_for(profile)==accepted['controller_channels'],'Physical body/controller changed')
    require(control.CRITERIA==prior['plan']['controller_criteria'],'Holding limits changed')
    require(q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)==policy,'Collision policy changed')
    response.verify_xml_delta(original_xml,xml_raw.decode(),policy,.005)
    old_rows={k:previous.canonical_rows(raw,t,rig) for k,(t,raw) in baselines.items()}
    plan=plan_record(control,old_metrics);bridge.ensure_unchanged(snapshots);out.mkdir()
    try:
        bridge.save_json_new(out/'plan.json',plan);bridge.write_new(out/'actuated_model.xml',xml_raw);bridge.save_json_new(out/'collision_policy.json',policy)
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        base=mj.MjModel.from_xml_string(base_xml);old_model=mj.MjModel.from_xml_string(original_xml);model=mj.MjModel.from_xml_string(xml_raw.decode())
        response.verify_native(mj,np,model,old_model,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge);channels=control.channels_for(profile)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        print('STEP45_MODEL_BOUND same_body same_controller same_integrator free_root=6',flush=True)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        probe=torso.native_relative_probe(mj,np,model,mapping,rig,profile,pp,nominal);bridge.save_json_new(out/'relative_orientation_probe.json',probe)
        refs={n:jt.BoundTimeline(rig,profile,mapping,pp,model.nq,nominal,p) for n,p in plan['references'].items()}
        target_geometry={n:jt.geometry(r,geoms,upper,surface,policy) for n,r in refs.items()}
        target_geometry['reflection']=validate_mirror(rig,nominal,plan['references'],previous.compare_pose,jt.evaluate)
        target_geometry['relative_measurements']={n:tm.relative_probe(r) for n,r in refs.items() if {'lumbar','thoracic'}<=set(r.specification()['timeline']['tracks'])}
        bridge.save_json_new(out/'target_geometry.json',target_geometry)
        print('STEP45_COMBINED_TARGET_GEOMETRY_VERIFIED',flush=True)
        trials=[];rows_by={};reproductions={}
        for label,recipe,dt,duration in TRIALS:
            if recipe not in ('arms_reference','torso_reference'):
                require(set(reproductions)==set(baselines) and all(r['passed'] for r in reproductions.values()),'Both component baselines must reproduce first')
            trial_model=mj.MjModel.from_xml_string(xml_raw.decode());response.verify_native(mj,np,trial_model,old_model,.005)
            tb,tf=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels);trial_model.opt.timestep=dt
            observer=observer_mod.ContactObserver(mj,np,trial_model,int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor')),policy['enabled_pairs'])
            reference=jt.BoundTimeline(rig,profile,mapping,pp,trial_model.nq,nominal,plan['references'][recipe])
            require(reference.specification()['timeline']['duration_s']==duration,'Clock mismatch')
            print(f'STEP45_RUN {label} continuous_duration={duration:g}s dt={dt:g}',flush=True)
            trial=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,nominal,reference,label,duration,True,out,check_fall=True,contact_observer=observer)
            trial['reference']=reference.specification()
            trial['independent_clearance']=q37.audit_canonical(out,trial,rig,upper,surface,policy,bridge)
            rel=tm.relative_probe(reference) if {'lumbar','thoracic'}<=set(reference.specification()['timeline']['tracks']) else None
            trial['motion_metrics']=tm.analyze(mj,np,trial_model,out,trial,reference,tb,mapping,bridge,rel)
            trial['motion_verdict']=tm.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,old_metrics.NOMINAL_LIMITS,rel)
            rows_by[label]=previous.canonical_rows((out/trial['canonical_file']).read_bytes(),trial,rig)
            trials.append(trial);bridge.save_json_new(out/(label+'_evaluation.json'),trial)
            print('STEP45_RECORDED',label,trial['motion_verdict']['status'],'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
            if label in baselines:
                reproduced=compare_component(baselines[label][0],trial,old_rows[label],rows_by[label],rig,previous)
                reproductions[label]=reproduced;bridge.save_json_new(out/(label+'_reproduction.json'),reproduced)
                require(reproduced['passed'],'Component baseline not reproduced; stop before combined trials: '+label)
                print('STEP45_COMPONENT_REPRODUCED',label,flush=True)
        comparisons={}
        cases=[('mirror_1000hz','left_lead_turn_1000hz','right_lead_turn_1000hz',True),('mirror_2000hz','left_lead_turn_2000hz','right_lead_turn_2000hz',True),
               ('left_timestep','left_lead_turn_1000hz','left_lead_turn_2000hz',False),('right_timestep','right_lead_turn_1000hz','right_lead_turn_2000hz',False)]
        by={t['label']:t for t in trials}
        for key,a,b,reflect in cases:
            c=previous.compare_trajectories(rig,rows_by[a],rows_by[b],reflect=reflect)
            c['both_trials_completed']=by[a]['completed'] and by[b]['completed']
            c['covers_full_declared_schedule']=c['both_trials_completed'] and c['complete_clock_coverage'] and c['common_samples']==1401
            comparisons[key]=c
        bridge.save_json_new(out/'trajectory_comparisons.json',comparisons)
        response.verify_recorded_outputs(bridge,out,trials);bridge.ensure_unchanged(snapshots);outcome=overall_outcome(trials)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'UPPER_BODY_COORDINATION_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':outcome['status'],'outcome':outcome,
                'mujoco_version':mj.__version__,'model_file':'actuated_model.xml','model_sha256':digest(xml_raw),'selected_response':'tau5ms',
                'controller':control.PROFILE,'controller_channels':channels,'plan':plan,'component_reproduction':reproductions,
                'reference_geometry':target_geometry,'relative_orientation_probe':probe,'trials':trials,'trajectory_comparisons':comparisons,
                'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
                'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:digest(b) for p,b in snapshots.items()},
                'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('UPPER_BODY_COORDINATION_EXPERIMENT_COMPLETE',flush=True);print(outcome['status'],flush=True);print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:bridge.save_json_new(out/'failure.json',{'status':'UPPER_BODY_COORDINATION_EXECUTION_FAILED','error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception:pass
        raise


def limitations():
    return ['Two mirrored 14-second combined upper-body schedules, not arbitrary dance, stepping or long-term balance.',
            'Tracks are parent-relative fixed-axis scalar curves; one writer per joint. No multi-axis blending or clip splicing.',
            'Same engineering masses, joint ranges, collision exclusions, sole proxies, contact law and bounded position servo.',
            'Right-leading also reverses the signed spine-turn order; both references are simulated independently.',
            'No root motor, welded foot, external support, live state/velocity reset, gain search, or hidden recovery.',
            'Relative chest/pelvis orientation is independent of world turning; root/foot yaw are diagnostics, not locks.',
            'Each integration state is measured; independent canonical comparisons use saved 100 Hz states.',
            'Timestep/mirror diagnostics are not continuous-time collision or convergence proofs.',
            'One source precondition is broadened; no numerical criteria are relaxed. No automatic candidate promotion.',
            'No Blender rendering, camera export, multiple people or training.']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--output-name',default='mujoco_step45')
    try:run(p.parse_args())
    except Exception as error:
        print('STEP45_STOP:',error,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
