#!/usr/bin/env python3
"""Step 44: isolated signed torso turns through the unchanged physical runner.

No source installation, controller change, second integration loop, live-state
correction, rendering, package retrieval, or automatic parameter search.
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
from joint_timeline import require, arm_recipe, torso_recipe, BoundTimeline, geometry, rotation_distance_deg, heading_deg, multiply, inverse
import timeline_metrics as measurements

SCHEMA='dancemotion.bounded_torso_motion_experiment.v1'
TRIALS=(('symmetric_reference_1000hz','bilateral',.001,12.),
        ('torso_turn_1000hz','torso',.001,14.),
        ('torso_turn_2000hz','torso',.0005,14.))


def digest(raw): return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            require(k not in result, 'Duplicate JSON key: '+k); result[k]=v
        return result
    def bad(s): raise ValueError('Nonfinite JSON: '+s)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)


def ordinary(root,relative):
    p=Path(relative)
    require(not p.is_absolute() and p.parts and '..' not in p.parts, 'Expected project-relative path')
    q=Path(root);require(not q.is_symlink(), 'Symlink root refused')
    for part in p.parts:
        q/=part;require(not q.is_symlink(), 'Symlink path refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve())
    return q


def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and all(c.isascii() and (c.isalnum() or c in '_-.') for c in name), 'Unsafe output name')
    return name


def package_check():
    p=HERE/'SHA256SUMS.json';raw=p.read_bytes();m=strict_json(raw)
    require(m['schema']=='dancemotion.package_hashes.v1', 'Wrong package manifest')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.sh','.md') and p.name!='SHA256SUMS.json'}
    require(actual==set(m['files']), 'Package file coverage changed')
    snap={str(p):raw}
    for rel,sha in m['files'].items():
        f=ordinary(HERE,rel);b=f.read_bytes();require(digest(b)==sha, 'Package changed: '+rel);snap[str(f)]=b
    return snap


def checkpoint(root):
    """The completed Step 43 receipt is the immediate accepted boundary."""
    snapshots=package_check();binding=strict_json((HERE/'checkpoint.json').read_bytes())
    def read(rel):
        p=ordinary(root,rel);raw=p.read_bytes();snapshots[str(p)]=raw;return raw
    raw=read('data/mujoco_step43/report.json')
    require(digest(raw)==binding['accepted_step43_report_sha256'], 'Different Step 43 checkpoint')
    report=strict_json(raw)
    require(report.get('status')=='MOVING_TARGET_EXPERIMENT_COMPLETE' and report.get('experiment_status')=='CONTINUOUS_ARM_COORDINATION_EXPERIMENT_COMPLETE' and report.get('motion_status')=='BOUNDED_COORDINATED_ARM_MOTION_ESTABLISHED' and report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED' and report.get('inputs_unchanged') is True and report.get('outcome',{}).get('passed') is True, 'Need completed passing Step 43')
    require(report['selected_response']=='tau5ms', 'Contact candidate changed')
    for rel,sha in report['input_sha256'].items():require(digest(read(rel))==sha, 'Accepted input changed: '+rel)
    require(report['model_file']=='actuated_model.xml', 'Unexpected model filename')
    xml=read('data/mujoco_step43/actuated_model.xml')
    require(digest(xml)==report['model_sha256']==binding['model_sha256'], 'Physical model changed')
    baseline=[t for t in report['trials'] if t['label']=='symmetric_reference_1000hz']
    require(len(baseline)==1 and baseline[0]['completed'] and baseline[0]['motion_verdict']['passed'], 'Missing passing symmetric baseline')
    baseline=baseline[0];valid_name(baseline['canonical_file'])
    raw=read('data/mujoco_step43/'+baseline['canonical_file'])
    require(digest(raw)==baseline['canonical_sha256'], 'Baseline recording changed')
    return report,baseline,raw,xml,snapshots


def bind_shared(root):
    base=root/'tools/mujoco_step43';old=sys.modules.get('coordinated_study')
    require(old is None or Path(old.__file__).resolve()==base/'coordinated_study.py', 'Conflicting study module')
    sys.path.insert(0,str(base));coord=importlib.import_module('coordinated_study')
    previous,shared=coord.bind_shared(root)
    return previous,shared


def plan_record(control,old_metrics):
    for k,v in old_metrics.NOMINAL_LIMITS.items():require(control.CRITERIA[k]==v,'Inherited numeric limit changed: '+k)
    return {'schema':SCHEMA,'references':{'bilateral':arm_recipe(),'torso':torso_recipe()},
            'trial_plan':[{'label':label,'reference':recipe,'timestep_s':dt,'duration_s':duration} for label,recipe,dt,duration in TRIALS],
            'maximum_integration_steps':sum(round(d/dt) for _,_,dt,d in TRIALS),
            'numeric_limits':copy.deepcopy(old_metrics.NOMINAL_LIMITS),
            'reach_minimum_fraction':.75,
            'reach_definition':'Mean signed rotation over each nonzero plateau, in each commanded direction; not an absolute-angle maximum',
            'phase_scope':'Every controlled internal joint, including uncommanded joints, in every knot interval after initial 0.5 seconds',
            'torso_observation':'Full chest orientation relative to pelvis; signed relative heading in both directions; pelvis/world/foot headings reported separately',
            'baseline_reproduction':{'position_tolerance_m':.0001,'orientation_tolerance_deg':.001,'gap_tolerance_m':.00005,'tracking_metric_tolerance_deg':.001},
            'controller_changed':False,'mechanics_changed':False,'existing_files_replaced':[],
            'combined_arm_and_torso_motion':False,'automatic_retuning':False,'failed_outcomes_retained':True}


def native_relative_probe(mj,np,model,mapping,rig,profile,pp,nominal):
    """Zero-step mapping/measurement controls, not standing evidence."""
    require(rig.joints['lumbar'].parent==rig.root and rig.joints['thoracic'].parent=='lumbar' and rig.joints['chest'].parent=='thoracic', 'Spine hierarchy changed')
    from joint_timeline import axis_quaternion
    controls=[]
    for label,root,spine in [('neutral',0.,0.),('spine_positive',0.,5.),('spine_negative',0.,-5.),('root_only',25.,0.),('root_and_spine',25.,5.),('negative_root_positive_spine',-25.,5.)]:
        person=copy.deepcopy(nominal);person['local_rotations'][rig.root]=axis_quaternion((0.,0.,1.),root)
        for j in ('lumbar','thoracic'):person['local_rotations'][j]=axis_quaternion((0.,0.,1.),spine)
        data=mj.MjData(model);data.qpos[:]=pp.encode_qpos(rig,person,mapping,profile,model.nq)
        before=data.qpos.copy();mj.mj_kinematics(model,data)
        require(np.array_equal(before,data.qpos) and data.time==0., 'Kinematics probe changed state/time')
        root_q=tuple(float(x) for x in data.xquat[mapping[rig.root]['body_id']]);chest_q=tuple(float(x) for x in data.xquat[mapping['chest']['body_id']])
        relative=multiply(inverse(root_q),chest_q)
        canonical,_=measurements.relative_rotation(rig,person,rig.root,'chest')
        error=rotation_distance_deg(relative,canonical);angle=heading_deg(relative)
        require(error<1e-8 and abs(angle-2*spine)<1e-8, 'Native relative orientation mismatch')
        controls.append({'label':label,'root_yaw_command_deg':root,'relative_chest_yaw_deg':angle,'expected_relative_chest_yaw_deg':2*spine,'native_vs_canonical_error_deg':error})
    print('TORSO_RELATIVE_ORIENTATION_NATIVE_VERIFIED cases=6 root_only_is_not_spine_motion',flush=True)
    return {'status':'TORSO_RELATIVE_ORIENTATION_NATIVE_VERIFIED','cases':controls,'simulation_steps':0,
            'meaning':'Kinematic measurement controls only; no physical state resets occur inside trials'}


def overall_outcome(trials):
    by={t['label']:t for t in trials}
    require(len(by)==len(trials) and set(by)=={r[0] for r in TRIALS}, 'Missing/duplicate planned trial')
    selected=[by[n] for n,recipe,_,_ in TRIALS if recipe=='torso']
    passed=all(t['motion_verdict']['passed'] and t['completed'] for t in selected)
    return {'status':'BOUNDED_TORSO_MOTION_ESTABLISHED' if passed else 'TORSO_MOTION_NOT_ESTABLISHED',
            'passed':passed,'timestep_passes':{str(round(1/t['timestep_s'])):t['motion_verdict']['passed'] for t in selected},
            'failed_trials':[t['label'] for t in selected if not t['motion_verdict']['passed']],
            'meaning':'Both signed turns in one isolated torso phrase at two timesteps; not combined arm/torso control or general balance'}


def run(args):
    start=time.monotonic();root=Path(args.project).resolve();valid_name(args.output_name);out=ordinary(root,'data/'+args.output_name)
    require(not out.exists(),'Output exists; preserve it and choose a fresh output name')
    print('STEP44_BIND_ACCEPTED_COORDINATION_CHECKPOINT',flush=True)
    accepted,baseline,baseline_raw,xml_raw,snapshots=checkpoint(root)
    previous,shared=bind_shared(root)
    old_ref,old_metrics,response,q37,context,prior,selected,policy,selected_xml,original_xml,more=shared
    snapshots.update(more)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml_raw==selected_xml.encode() and control.channels_for(profile)==accepted['controller_channels'], 'Selected body/controller changed')
    require(control.CRITERIA==prior['plan']['controller_criteria'], 'Holding criteria changed')
    require(q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)==policy,'Collision graph changed')
    response.verify_xml_delta(original_xml,xml_raw.decode(),policy,.005)
    old_rows=previous.canonical_rows(baseline_raw,baseline,rig)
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
        print('STEP44_MODEL_BOUND same_xml same_controller same_integrator free_root=6',flush=True)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        probe=native_relative_probe(mj,np,model,mapping,rig,profile,pp,nominal);bridge.save_json_new(out/'relative_orientation_probe.json',probe)
        refs={n:BoundTimeline(rig,profile,mapping,pp,model.nq,nominal,p) for n,p in plan['references'].items()}
        # The old arm helper is used here only as a regression oracle, never as
        # an alternative reference for physical execution in this experiment.
        equality=0.
        for i in range(1201):
            old=old_ref.person_at(nominal,i/100.);new=refs['bilateral'].person_at(i/100.)
            m,a,_,_=previous.compare_pose(rig,old,new)
            require(m<=1e-12 and a<=1e-8,'Named-joint baseline changed accepted arm target');equality=max(equality,m)
        target_geometry={n:geometry(r,geoms,upper,surface,policy) for n,r in refs.items()}
        target_geometry['legacy_target_comparison']={'samples':1201,'maximum_joint_position_difference_m':equality}
        target_geometry['torso_measurement_plan']=measurements.relative_probe(refs['torso'])
        bridge.save_json_new(out/'target_geometry.json',target_geometry)
        print('STEP44_NAMED_TARGET_GEOMETRY_VERIFIED',flush=True)
        trials=[];rows_by={};reproduction=None
        for label,recipe,dt,duration in TRIALS:
            trial_model=mj.MjModel.from_xml_string(xml_raw.decode());response.verify_native(mj,np,trial_model,old_model,.005)
            tb,tf=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels);trial_model.opt.timestep=dt
            observer=observer_mod.ContactObserver(mj,np,trial_model,int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor')),policy['enabled_pairs'])
            reference=BoundTimeline(rig,profile,mapping,pp,trial_model.nq,nominal,plan['references'][recipe])
            require(reference.specification()['timeline']['duration_s']==duration,'Reference/trial duration mismatch')
            print(f'STEP44_RUN {label} duration={duration:g}s dt={dt:g}',flush=True)
            # One invocation, one initialization for the entire signed turn cycle.
            trial=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,nominal,reference,label,duration,True,out,check_fall=True,contact_observer=observer)
            trial['reference']=reference.specification()
            trial['independent_clearance']=q37.audit_canonical(out,trial,rig,upper,surface,policy,bridge)
            rel=measurements.relative_probe(reference) if recipe=='torso' else None
            trial['motion_metrics']=measurements.analyze(mj,np,trial_model,out,trial,reference,tb,mapping,bridge,rel)
            trial['motion_verdict']=measurements.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,old_metrics.NOMINAL_LIMITS,rel)
            rows_by[label]=previous.canonical_rows((out/trial['canonical_file']).read_bytes(),trial,rig)
            trials.append(trial);bridge.save_json_new(out/(label+'_evaluation.json'),trial)
            print('STEP44_RECORDED',label,trial['motion_verdict']['status'],'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
            if recipe=='bilateral':
                reproduction=previous.compare_baseline(baseline,trial,old_rows,rows_by[label],rig)
                bridge.save_json_new(out/'baseline_reproduction.json',reproduction)
                require(reproduction['passed'],'Symmetric baseline not reproduced; stop before torso trials')
                print('STEP44_SYMMETRIC_BASELINE_REPRODUCED',flush=True)
        comparison=previous.compare_trajectories(rig,rows_by['torso_turn_1000hz'],rows_by['torso_turn_2000hz'])
        comparison['both_trials_completed']=all(t['completed'] for t in trials if t['label'].startswith('torso_turn_'))
        comparison['covers_full_declared_schedule']=comparison['both_trials_completed'] and comparison['common_samples']==1401
        response.verify_recorded_outputs(bridge,out,trials);bridge.ensure_unchanged(snapshots);outcome=overall_outcome(trials)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'TORSO_MOTION_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':outcome['status'],'outcome':outcome,
                'mujoco_version':mj.__version__,'model_file':'actuated_model.xml','model_sha256':digest(xml_raw),
                'selected_response':'tau5ms','controller':control.PROFILE,'controller_channels':channels,
                'plan':plan,'baseline_reproduction':reproduction,'reference_geometry':target_geometry,
                'relative_orientation_probe':probe,'trials':trials,'timestep_comparison':comparison,
                'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
                'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:digest(b) for p,b in snapshots.items()},
                'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('TORSO_MOTION_EXPERIMENT_COMPLETE',flush=True);print(outcome['status'],flush=True);print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:bridge.save_json_new(out/'failure.json',{'status':'TORSO_MOTION_EXECUTION_FAILED','error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception:pass
        raise


def limitations():
    return ['One isolated 14-second torso phrase; combined torso/arm movement is not tested.',
            '5 degrees at each lumbar/thoracic joint yields an intended +/-10 degree chest turn; engineering targets, not human anatomical calibration.',
            'Named tracks currently use fixed local axes with scalar quintic curves; arbitrary multi-axis rotations are outside this reference profile.',
            'Same accepted inertias, broad joint limits, attachment exclusions, sole proxies, floor law and soft self-contact.',
            'No root actuator, welded feet, external support, live pose resets, velocity resets, gain search or automatic recovery.',
            'Uncommanded local joints retain neutral targets, not world-space locks; real root/feet can respond.',
            'Relative chest/pelvis orientation is scored separately; root/foot headings are diagnostics, not newly fixed constraints.',
            'Every integration state is measured; independent capsule/trajectory crosschecks use 100 Hz saved states.',
            'Two timesteps are a sensitivity check, not continuous-time collision or convergence proof.',
            'No existing source or previous output is replaced; the old arm-specific harnesses remain historical evidence.',
            'No camera capture, Blender export, multi-person physics, learning or model training.']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--output-name',default='mujoco_step44')
    try:run(p.parse_args())
    except Exception as e:
        print('STEP44_STOP:',e,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)


if __name__=='__main__':main()
