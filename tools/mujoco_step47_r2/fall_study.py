#!/usr/bin/env python3
"""Step47: fixed-horizon observation of the failed bend; unchanged physics/control.

Reproduce each Step46 failed prefix, then keep recording the original 12-second
powered schedule. The original fall threshold becomes a latched observation,
not a termination instruction. Numerical integrity remains enforced by the same
runner. Existing motion scores remain failures even if the body later recovers.
"""
from __future__ import annotations
import argparse, copy, gzip, hashlib, importlib, json, math, sys, time, traceback
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
sys.dont_write_bytecode=True
from fall_metrics import require, PrefixCheck, outcomes, EVENT_LIMITS, PREFIX_ABS_TOL
from fall_observer import FallObserver, native_measurement_probe
HERE=Path(__file__).resolve().parent
SCHEMA='dancemotion.fixed_horizon_fall_observation.v1'
TRIALS=(('bend_observed_1000hz','bend_rise_1000hz',.001),
        ('bend_observed_2000hz','bend_rise_2000hz',.0005))
DURATION=12.


def digest(raw): return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            require(k not in result,'Duplicate JSON key: '+k);result[k]=v
        return result
    def bad(value): raise ValueError('Nonfinite JSON: '+value)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)


def ordinary(root,rel):
    p=Path(rel);require(not p.is_absolute() and p.parts and '..' not in p.parts,'Expected project-relative path')
    q=Path(root);require(not q.is_symlink(),'Symlink root refused')
    for part in p.parts:
        q/=part;require(not q.is_symlink(),'Symlink path refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve());return q


def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in name),'Unsafe output name')
    return name


def package_check():
    raw=ordinary(HERE,'SHA256SUMS.json').read_bytes();m=strict_json(raw)
    require(m['schema']=='dancemotion.package_hashes.v1','Package schema changed')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.sh','.md') and p.name!='SHA256SUMS.json'}
    require(actual==set(m['files']),'Package coverage changed')
    snapshots={str(HERE/'SHA256SUMS.json'):raw}
    for rel,sha in m['files'].items():
        p=ordinary(HERE,rel);b=p.read_bytes();require(digest(b)==sha,'Package changed: '+rel);snapshots[str(p)]=b
    return snapshots


def checkpoint(root):
    snapshots=package_check();binding=strict_json((HERE/'checkpoint.json').read_bytes())
    def read(rel):
        p=ordinary(root,rel);b=p.read_bytes();snapshots[str(p)]=b;return b
    raw=read('data/mujoco_step46/report.json')
    require(digest(raw)==binding['step46_report_sha256'],'Different Step46 result; preserve it for review')
    report=strict_json(raw)
    require(report.get('experiment_status')=='LOWER_BODY_MOTION_EXPERIMENT_COMPLETE' and
            report.get('motion_status')=='LOWER_BODY_MOTION_NOT_ESTABLISHED' and
            report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED' and report.get('inputs_unchanged') is True,
            'Expected the completed, retained failed-bend experiment')
    require(report['baseline_reproduction']['passed'] is True,'Previous upper-body baseline was not reproduced')
    for rel,sha in report['input_sha256'].items():
        require(digest(read(rel))==sha,'Step46 input changed: '+rel)
    require(report['model_file']=='actuated_model.xml','Unexpected model filename')
    xml=read('data/mujoco_step46/actuated_model.xml')
    require(digest(xml)==report['model_sha256']==binding['model_sha256'],'Physical model changed')
    originals={}
    for _,label,dt in TRIALS:
        rows=[t for t in report['trials'] if t['label']==label]
        require(len(rows)==1,'Original trial coverage differs');t=rows[0]
        require(t['stop_reason']=='fall_height_or_tilt' and not t['completed'] and not t['motion_verdict']['passed']
                and t['timestep_s']==dt and t['powered'] is True,'Expected retained powered fall prefix')
        require(t['trace_file']==label+'.jsonl.gz' and t['canonical_file']==label+'_canonical.jsonl.gz','Unexpected recording filenames')
        traw=read('data/mujoco_step46/'+t['trace_file']);craw=read('data/mujoco_step46/'+t['canonical_file'])
        require(digest(traw)==t['trace_sha256'] and digest(craw)==t['canonical_sha256'],'Original failed recordings changed')
        records=[strict_json(line) for line in gzip.decompress(traw).splitlines()]
        require(len(records)==t['trace_samples']==t['integration_steps']+1,'Original dense recording incomplete')
        PrefixCheck(records,dt,t['duration_s'])
        originals[label]=(t,records)
    return report,xml,originals,snapshots


def bind_shared(root):
    base=root/'tools/mujoco_step46'
    for name in ('lower_study','lower_reference','lower_metrics'):
        old=sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve()==base/(name+'.py'),'Conflicting module: '+name)
    sys.path.insert(0,str(base))
    lower=importlib.import_module('lower_study')
    # Bind the established shared dependency graph before importing its clients.
    # lower_reference and lower_metrics import joint_timeline at module load.
    shared=lower.bind_shared(root)
    ref=importlib.import_module('lower_reference')
    lm=importlib.import_module('lower_metrics')
    return lower,ref,lm,shared


def plan_record(report,criteria):
    return {'schema':SCHEMA,'trial_plan':[{'label':n,'original_trial':old,'timestep_s':dt,'observation_duration_s':DURATION}
                                        for n,old,dt in TRIALS],
            'maximum_integration_steps':36000,'reference':copy.deepcopy(report['plan']['references']['bend_rise']),
            'reference_anchors':copy.deepcopy(report['plan']['reference_anchors']['bend_rise']),
            'observation_policy':'Fixed 12-second horizon, same controller/reference throughout; no state resume or change at fall.',
            'fall_detection':{'height_below_m':criteria['fall_root_height_m'],'tilt_above_deg':criteria['fall_tilt_deg'],
                              'effect':'Latch event and unsuccessful task; do not stop observation.'},
            'nominal_upright_limits':{'root_tilt_max_deg':criteria['root_tilt_max_deg'],'root_height_loss_max_m':criteria['root_height_loss_max_m']},
            'event_limits':dict(EVENT_LIMITS),'prefix_absolute_tolerances':dict(PREFIX_ABS_TOL),
            'integrity_policy':'Unchanged runner checks finite state/acceleration, engine warnings, clock, motor routing, external force and state mutation.',
            'contact_quality_policy':'Retain original 5mm geometric budget as a qualification, not an instruction to hide an impact.',
            'controller_changed':False,'model_changed':False,'reference_changed':False,'existing_files_replaced':[],
            'reset_at_original_cutoff':False,'gains_or_torque_limits_changed':False,'automatic_retuning':False,
            'native_output_not_human_fall_validation':True}


def verify_sidecar(path,trial,bridge):
    count=0;last=None
    with gzip.open(path,'rb') as stream:
        for line in stream:
            r=bridge.strict_json(line)
            require(r['integration_index']==count and abs(r['time_seconds']-count*trial['timestep_s'])<1e-8,'Diagnostic clock differs')
            count+=1;last=r['time_seconds']
    require(count==trial['trace_samples'] and abs(last-trial['duration_s'])<1e-10,'Diagnostic coverage differs')
    return {'file':path.name,'sha256':digest(path.read_bytes()),'states':count,'last_recorded_time_s':last}


def overall(trials):
    require(len(trials)==2 and {t['label'] for t in trials}=={n for n,_,_ in TRIALS},'Missing declared observation trial')
    require(all(t['prefix_reproduction']['passed'] for t in trials),'Missing failed-prefix reproduction')
    captured=all(t['fall_outcome']['aftermath_recorded'] for t in trials)
    return {'status':'FALL_AFTERMATH_RECORDED' if captured else 'FALL_AFTERMATH_NOT_FULLY_OBSERVED',
            'observation_horizons_completed':all(t['completed'] for t in trials),
            'both_landings_observed':all(t['fall_events']['nonsole_landing_observed'] for t in trials),
            'both_low_motion_dwells_observed':all(t['fall_events']['low_motion_dwell_observed'] for t in trials),
            'within_prior_proxy_budgets':all(t['fall_outcome']['within_prior_proxy_budgets'] for t in trials),
            'original_bend_failure_preserved':all(not t['motion_verdict']['passed'] for t in trials),
            'human_fall_realism_validated':False,'approved_as_training_data':False}


def run(args):
    start=time.monotonic();rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    valid_name(args.output_name);out=ordinary(root,'data/'+args.output_name)
    require(not out.exists(),'Output exists; preserve it rather than overwrite')
    require(HERE.is_relative_to(root),'Extract this package inside the project tools directory')
    require(not ordinary(root,'data/'+args.output_name+'_return.zip').exists(),'Return package already exists; preserve it')
    print('STEP47_BIND_FAILED_BEND_EVIDENCE',flush=True)
    prior,xml,originals,snapshots=checkpoint(root)
    lower,lower_ref,lm,shared=bind_shared(root)
    combined,jt,tm,torso,previous,underlying=shared
    old_ref,old_metrics,response,q37,context,selection,selected,policy,selected_xml,original_xml,more=underlying
    for k,v in more.items():
        require(k not in snapshots or snapshots[k]==v,'Input changed during binding: '+k);snapshots[k]=v
    exp,control,observer_module,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml==selected_xml.encode() and control.channels_for(profile)==prior['controller_channels'],'Body or controller changed')
    require(control.CRITERIA==selection['plan']['controller_criteria'],'Controller criteria changed')
    require(lower_ref.recipe()==prior['plan']['references']['bend_rise'],'Bend reference changed')
    require(list(lower_ref.ANCHORS)==prior['plan']['reference_anchors']['bend_rise'],'Reference anchors changed')
    plan=plan_record(prior,control.CRITERIA);bridge.ensure_unchanged(snapshots);out.mkdir()
    active_observer=None;trials=[]
    try:
        bridge.save_json_new(out/'plan.json',plan);bridge.write_new(out/'actuated_model.xml',xml);bridge.save_json_new(out/'collision_policy.json',policy)
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        base=mj.MjModel.from_xml_string(base_xml);oldmodel=mj.MjModel.from_xml_string(original_xml)
        model=mj.MjModel.from_xml_string(xml.decode());response.verify_native(mj,np,model,oldmodel,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge);channels=control.channels_for(profile)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        native=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native)
        probe=native_measurement_probe(mj,np);bridge.save_json_new(out/'contact_measurement_probe.json',probe)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        reference=jt.BoundTimeline(rig,profile,mapping,pp,model.nq,nominal,plan['reference'],anchor_frames=plan['reference_anchors'])
        for label,old_label,dt in TRIALS:
            old,old_rows=originals[old_label]
            require(reference.specification()==old['reference'],'Bound reference/placement differs from the failed trial')
            trial_model=mj.MjModel.from_xml_string(xml.decode());response.verify_native(mj,np,trial_model,oldmodel,.005)
            tb,tf=exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels);trial_model.opt.timestep=dt
            floor=int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor'))
            base_observer=observer_module.ContactObserver(mj,np,trial_model,floor,policy['enabled_pairs'])
            prefix=PrefixCheck(old_rows,dt,old['duration_s'])
            diagnostic_path=out/(label+'_observations.jsonl.gz')
            print(f'STEP47_OBSERVE {label} horizon=12s original_cutoff={old["duration_s"]:.7g}s powered_schedule=unchanged',flush=True)
            with diagnostic_path.open('xb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as compressed:
                active_observer=FallObserver(base_observer,mj,np,mapping,rig.root,reference,prefix,
                                             control.CRITERIA,nominal['root_position'][2],compressed)
                # The existing runner already distinguishes bounded observation from cutoff testing.
                # No duplicate loop, dynamically altered thresholds, monkey patch or controller change.
                trial=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,
                                    nominal,reference,label,DURATION,True,out,
                                    check_fall=False,contact_observer=active_observer)
            trial['reference']=reference.specification();trial['observation_completed']=trial['completed']
            trial['prefix_reproduction']=prefix.report()
            require(trial['prefix_reproduction']['passed'],'Failed prefix not fully reproduced')
            trial['fall_events']=active_observer.events.report(trial['duration_s'])
            event=trial['fall_events']['events'].get('first_original_fall_cutoff_crossing')
            require(event and event['integration_index']==old['integration_steps'] and
                    abs(event['time_seconds']-old['duration_s'])<1e-10,'Original cutoff not observed at its reproduced endpoint')
            trial['diagnostic_trace']=verify_sidecar(diagnostic_path,trial,bridge)
            trial['independent_clearance']=q37.audit_canonical(out,trial,rig,upper,surface,policy,bridge)
            trial['motion_metrics']=tm.analyze(mj,np,trial_model,out,trial,reference,tb,mapping,bridge,None)
            trial['motion_verdict']=tm.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,old_metrics.NOMINAL_LIMITS,None)
            trial['lower_body_metrics']=lm.analyze(out,trial,reference,bridge)
            trial['lower_body_verdict']=lm.verdict(trial,trial['lower_body_metrics'],reference)
            checks=trial['motion_verdict']['checks'];checks.update(trial['lower_body_verdict']['checks'])
            checks['no_recorded_fall_event']=not trial['fall_events']['fall_detected']
            trial['motion_verdict'].update(passed=all(checks.values()),status='BOUNDED_JOINT_MOTION_ESTABLISHED' if all(checks.values()) else 'JOINT_MOTION_NOT_ESTABLISHED',failed_checks=[k for k,v in checks.items() if not v])
            trial['fall_outcome']=outcomes(trial,trial['fall_events'],trial['independent_clearance'])
            trials.append(trial);bridge.save_json_new(out/(label+'_evaluation.json'),trial)
            print(f'STEP47_RECORDED {label} observation_complete={trial["completed"]} bend_passed={trial["motion_verdict"]["passed"]} landing_observed={trial["fall_events"]["nonsole_landing_observed"]}',flush=True)
        response.verify_recorded_outputs(bridge,out,trials);bridge.ensure_unchanged(snapshots)
        outcome=overall(trials)
        result={'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'FALL_OBSERVATION_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':'LOWER_BODY_MOTION_NOT_ESTABLISHED',
                'observation_status':outcome['status'],'outcome':outcome,'mujoco_version':mj.__version__,
                'prior_step46_report_sha256':digest(snapshots[str(root/'data/mujoco_step46/report.json')]),
                'model_file':'actuated_model.xml','model_sha256':digest(xml),'controller':control.PROFILE,'controller_channels':channels,
                'plan':plan,'trials':trials,'simulation_steps':sum(t['integration_steps'] for t in trials),
                'inputs_unchanged':True,'input_sha256':{str(Path(k).relative_to(root)):digest(v) for k,v in snapshots.items()},
                'elapsed_seconds':time.monotonic()-start,
                'limitations':['Same engineering mannequin, not calibrated human impact or protective behavior.',
                    'Original powered controller follows the original bend/rise targets even after falling; not a trained recovery policy.',
                    'Contact-point hull and COM projection are diagnostics, not a sufficient dynamic-balance condition.',
                    'A degenerate contact hull or negligible vertical force has undefined margin/CoP, not an invented zero.',
                    'The former cutoff is a late posture-loss threshold, not the onset of imbalance.',
                    'Completing observation never erases the failed bend; exceeding geometric budgets disqualifies the candidate, not its raw evidence.',
                    'No guarantee of settling before the fixed horizon; low-speed dwell is reported separately.',
                    'No rendering, learning, multi-person dynamics or automatic training-data promotion.']}
        bridge.save_json_new(out/'report.json',result)
        events={t['label']:t['fall_events'] for t in trials};bridge.save_json_new(out/'events.json',events)
        bundle=ordinary(root,'data/'+args.output_name+'_return.zip')
        with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
            for name in ('report.json','events.json','plan.json','contact_measurement_probe.json'):
                z.write(out/name,arcname=name)
            for trial in trials:
                name=trial['diagnostic_trace']['file']
                z.write(out/name,arcname=name)
        print('FALL_OBSERVATION_EXPERIMENT_COMPLETE',flush=True);print(outcome['status'],flush=True)
        print('Original bend remains: LOWER_BODY_MOTION_NOT_ESTABLISHED',flush=True)
        print('Prior proxy budgets satisfied:',outcome['within_prior_proxy_budgets'],flush=True)
        print('Report:',out/'report.json',flush=True);print('Return package:',bundle,flush=True)
        return result
    except BaseException as error:
        try:
            detail={'status':'FALL_OBSERVATION_EXECUTION_FAILED','error_type':type(error).__name__,'error':str(error),
                    'partial_outputs_preserved':True,'completed_trials':[t['label'] for t in trials]}
            if active_observer is not None:
                detail['current_trial_prefix']=active_observer.prefix.report()
                detail['events_so_far']=dict(active_observer.events.events)
            bridge.save_json_new(out/'failure.json',detail)
        except Exception:pass
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='mujoco_step47');a=p.parse_args()
    try:run(a)
    except Exception as error:
        print('STEP47_STOP:',error,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
