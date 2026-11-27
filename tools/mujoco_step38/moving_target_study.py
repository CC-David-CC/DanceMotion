#!/usr/bin/env python3
"""Step 38: one slow arm reference on the visually accepted 5 ms mannequin.

One shared integration loop; unchanged control law. Desired poses are inputs,
actual integrated poses are outputs. No reset, retuning, renderer, or training.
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

sys.dont_write_bytecode = True
from arm_reference import ArmReference, DURATION, reference_geometry, specification, require
from motion_measurements import analyze_recording, criteria_record, moving_verdict

HERE = Path(__file__).resolve().parent
SCHEMA = 'dancemotion.bounded_moving_target_experiment.v1'
TRIALS = (('hold_reference_1000hz', .001, 4., False),
          ('arm_motion_1000hz', .001, DURATION, True),
          ('arm_motion_2000hz', .0005, DURATION, True))


def digest(raw): return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        out = {}
        for k,v in items:
            require(k not in out, 'Duplicate JSON key: '+k); out[k]=v
        return out
    def bad(x): raise ValueError('Nonfinite JSON constant: '+x)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def ordinary(root: Path, name: str) -> Path:
    p = Path(name)
    require(not p.is_absolute() and p.parts and all(x not in ('.','..') for x in p.parts),
            'Expected project-relative path')
    out = root
    for part in p.parts:
        out /= part
        require(not out.is_symlink(), 'Symlink refused: '+str(out))
    out.resolve().relative_to(root.resolve())
    return out


def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in name), 'Unsafe output name')
    return name


def load_selection(root: Path, installed: bool = True):
    """Bind actual report/model bytes; accept only the declared runner migration.

    The older receipt continues to describe its original source version. A new
    runner manifest records the explicit two-file code transition rather than
    rewriting history or pretending old code hashes describe the new runner.
    """
    snapshots = {}
    def load(relative):
        p = ordinary(root, relative); raw = p.read_bytes(); snapshots[str(p)] = raw
        return raw
    raw = load('data/mujoco_step37b/report.json'); report = strict_json(raw)
    require(report.get('status') == 'CONTACT_RESPONSE_STUDY_COMPLETE' and
            report.get('inputs_unchanged') is True and report.get('baseline_reproduction',{}).get('passed') is True,
            'Need the completed reproducible Step 37B study')
    recipes = [r for r in report['recipes'] if r['recipe']['name'] == 'tau5ms']
    require(len(recipes)==1 and 'tau5ms' in report['bounded_passes'], 'Missing accepted 5 ms candidate')
    selected = recipes[0]
    require(selected['status']=='BOUNDED_SELF_CONTACT_QUALIFIED' and selected['qualification']['passed'] is True,
            '5 ms self-contact qualification failed')
    require(selected['recipe']['normal_solref']==[.005,1.] and
            selected['recipe']['friction_solref']==[.01,1.], 'Selected contact law changed')
    require(report['plan']['self_penetration_budget_m']==.005, 'Contact budget changed')
    require(digest(load('data/mujoco_step37/report.json'))==report['prior_report_sha256'],
            'Step 37 ancestry mismatch')
    manifest_path = HERE/'runner_manifest.json'
    manifest_raw = manifest_path.read_bytes(); manifest = strict_json(manifest_raw)
    snapshots[str(manifest_path)] = manifest_raw
    transitions = manifest['files']
    require(set(transitions)=={'tools/mujoco_step36/experiment.py','tools/mujoco_step36/replay.py'},
            'Unexpected shared source transition')
    for rel, oldsha in report['implementation_sha256'].items():
        data = load(rel)
        if rel in transitions:
            item = transitions[rel]
            require(oldsha==item['before_sha256'], 'Runner ancestor differs: '+rel)
            wanted = item['after_sha256'] if installed else item['before_sha256']
        else: wanted=oldsha
        require(digest(data)==wanted, 'Installed code differs from selected checkpoint: '+rel)
    # Read actual selected model, not a regenerated unmeasured alternative.
    xml = load('data/mujoco_step37b_tau5ms/actuated_model.xml')
    require(digest(xml)==selected['model_sha256'], 'Selected candidate model changed')
    policy = strict_json(load('data/mujoco_step37/collision_policy.json'))
    require(len(policy['enabled_pairs'])==609 and len(policy['excluded_pairs'])==57, 'Contact graph changed')
    original_xml = load('data/mujoco_step37/actuated_model.xml')
    prior = strict_json(snapshots[str(root/'data/mujoco_step37/report.json')])
    require(digest(original_xml)==prior['model_sha256'], 'Prior model changed')
    for path in HERE.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.json','.sh') and '__pycache__' not in path.parts:
            require(not path.is_symlink(), 'Package symlink refused'); snapshots[str(path)] = path.read_bytes()
    return report, selected, policy, xml.decode(), original_xml.decode(), snapshots


def bind_project(root, snapshots):
    for directory,names in [('mujoco_step37b',('contact_response_study',)),
                            ('mujoco_step37',('qualify_self_contact','collision_policy'))]:
        base=root/'tools'/directory
        for name in names:
            previous=sys.modules.get(name)
            require(previous is None or Path(previous.__file__).resolve()==base/(name+'.py'), 'Conflicting module '+name)
        sys.path.insert(0,str(base))
    response=importlib.import_module('contact_response_study')
    q37=importlib.import_module('qualify_self_contact')
    context=q37.bind_project(root); snapshots.update(context[13])
    return response,q37,context


def plan_record(control_criteria):
    return {'schema':SCHEMA, 'selected_response':'tau5ms', 'reference':specification(),
            'trial_plan':[{'label':n,'timestep_s':dt,'duration_s':d,'timed_target':moving}
                          for n,dt,d,moving in TRIALS],
            'maximum_integration_steps':sum(round(d/dt) for n,dt,d,moving in TRIALS),
            'criteria':criteria_record(control_criteria),
            'reference_reproduction':{'final_com_tolerance_m':1e-4,'gap_tolerance_m':5e-5},
            'controller_gains_and_force_law_changed':False,
            'automatic_retuning':False, 'failure_retained':True}


def compare_static(selected, trial):
    old=next(t for t in selected['trials'] if t['label']=='hold_1000hz')
    gap=abs(trial['self_contact_observations']['minimum_gap_capped_m']-old['minimum_self_gap_m'])
    com=math.dist(trial['final_com_m'],old['final_com_m'])
    passed=trial['completed'] and trial['posture_hold']['passed'] and old['hold']['passed'] and gap<=5e-5 and com<=1e-4
    return {'passed':passed,'minimum_gap_difference_m':gap,'final_com_difference_m':com,
            'meaning':'Same static target through the extended shared runner; no gain/contact changes'}


def run(args):
    start=time.monotonic(); root=Path(args.project).resolve();valid_name(args.output_name)
    out=ordinary(root,'data/'+args.output_name)
    require(not out.exists(), 'Output exists: preserve it and choose a fresh --output-name')
    print('STEP38_BIND_ACCEPTED_5MS_CHECKPOINT',flush=True)
    prior,selected,policy,xml,original_xml,snapshots=load_selection(root)
    response,q37,context=bind_project(root,snapshots)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(control.CRITERIA==prior['plan']['controller_criteria'], 'Inherited standing criteria changed')
    expected_policy=q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)
    require(expected_policy==policy,'Physical policy no longer matches accepted geometry')
    response.verify_xml_delta(original_xml,xml,policy,.005)
    plan=plan_record(control.CRITERIA)
    bridge.ensure_unchanged(snapshots);out.mkdir()
    try:
        bridge.save_json_new(out/'plan.json',plan)
        bridge.write_new(out/'actuated_model.xml',xml.encode())
        bridge.save_json_new(out/'collision_policy.json',policy)
        bridge.save_json_new(out/'reference.json',specification())
        bridge.save_json_new(out/'selection.json',{
            'recipe':'tau5ms','basis':'Step 37B bounded pass and operator visual acceptance; explicit selection for this experiment only',
            'study_sha256':digest(snapshots[str(root/'data/mujoco_step37b/report.json')]),
            'model_sha256':selected['model_sha256'],'source_model_replaced':False})
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        base=mj.MjModel.from_xml_string(base_xml); reference_model=mj.MjModel.from_xml_string(original_xml)
        model=mj.MjModel.from_xml_string(xml)
        response.verify_native(mj,np,model,reference_model,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge)
        channels=control.channels_for(profile)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        print('STEP38_MODEL_BOUND mechanics=unchanged normal_contact=5ms channels=35 free_root=6',flush=True)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,
                        rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001'
        nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        reference=ArmReference(rig,profile,mapping,pp,model.nq,nominal)
        geometry=reference_geometry(nominal,rig,profile,pp,geoms,upper,surface,policy)
        bridge.save_json_new(out/'target_geometry.json',geometry)
        print('STEP38_REFERENCE_GEOMETRY_CHECKED samples=1201 duration=12s',flush=True)
        trials=[]; reproduction=None
        for label,dt,duration,moving in TRIALS:
            trial_model=mj.MjModel.from_xml_string(xml)
            response.verify_native(mj,np,trial_model,reference_model,.005)
            trial_bindings,trial_free=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels)
            trial_model.opt.timestep=dt
            floor=int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor'))
            observer=observer_mod.ContactObserver(mj,np,trial_model,floor,policy['enabled_pairs'])
            target=reference if moving else np.asarray(reference(0.))
            print('STEP38_RUN',label,flush=True)
            t=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,trial_bindings,
                           trial_free,nominal,target,label,duration,True,out,check_fall=True,contact_observer=observer)
            t['independent_clearance']=q37.audit_canonical(out,t,rig,upper,surface,policy,bridge)
            if moving:
                t['motion_metrics']=analyze_recording(mj,np,trial_model,out,t,reference,trial_bindings,mapping,bridge)
                t['motion_verdict']=moving_verdict(t,t['motion_metrics'],t['independent_clearance'])
                print('STEP38_RECORDED',label,t['motion_verdict']['status'],
                      'failed='+','.join(t['motion_verdict']['failed_checks']),flush=True)
            else:
                reproduction=compare_static(selected,t)
                bridge.save_json_new(out/'baseline_reproduction.json',reproduction)
                require(reproduction['passed'],'Static baseline not reproduced; stop before moving trials')
                print('STEP38_STATIC_REFERENCE_REPRODUCED',flush=True)
            trials.append(t)
            bridge.save_json_new(out/(label+'_evaluation.json'),t)
        bridge.ensure_unchanged(snapshots)
        response.verify_recorded_outputs(bridge,out,trials)
        moving=[t for t in trials if t.get('motion_verdict') is not None]
        passed=len(moving)==2 and all(t['motion_verdict']['passed'] for t in moving)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],
                'motion_status':'BOUNDED_ARM_MOTION_ESTABLISHED' if passed else 'ARM_MOTION_NOT_ESTABLISHED',
                'mujoco_version':mj.__version__,'selected_response':'tau5ms',
                'model_file':'actuated_model.xml','model_sha256':digest(xml.encode()),
                'controller':control.PROFILE,'controller_channels':channels,
                'plan':plan,'baseline_reproduction':reproduction,'reference_geometry':geometry,
                'trials':trials,'simulation_steps':sum(t['integration_steps'] for t in trials),
                'timestep_comparison':{'final_com_difference_m':math.dist(moving[0]['final_com_m'],moving[1]['final_com_m']),
                    'common_completed_duration':all(t['completed'] for t in moving),
                    'meaning':'Compare outcomes first; two timesteps are not a convergence proof'},
                'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:digest(b)
                                for p,b in snapshots.items()},
                'inputs_unchanged':True,'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('MOVING_TARGET_EXPERIMENT_COMPLETE',flush=True)
        print(result['motion_status'],flush=True)
        print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:
            bridge.save_json_new(out/'failure.json',{'status':'MOVING_TARGET_EXECUTION_FAILED',
                'error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception: pass
        raise


def limitations():
    return ['One 12-second symmetric arm reference; no full Step 33 dance, locomotion or learned balance.',
            '5 ms contact selection applies to this experiment; no old model or recording overwritten.',
            'Same engineering inertias, joint limits, attachment exclusions and rigid sole proxies; not calibrated humans.',
            'Position reference only; existing damping acts on actual velocity. No desired-velocity/acceleration feedforward.',
            'No free-root motor, external support, pose overwrite, force injection, gain retuning or hidden recovery.',
            'Each integration state is measured; independent canonical capsule crosschecks use 100 Hz samples.',
            '5 mm soft-contact budget is inherited, not anatomical precision or production label tolerance.',
            'Standing/moving failures are retained; experiment completion and actuation validity do not imply motion success.',
            'MuJoCo replay only; no Blender export, multi-person physics, camera capture or training.',
            'Interactive viewer execution and visual acceptance remain separate checks.']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='mujoco_step38')
    try: run(p.parse_args())
    except Exception as error:
        print('STEP38_STOP:',error,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__': main()
