#!/usr/bin/env python3
"""Step49: compare the old servo and one support-aware policy on the SAME bend.

One shared native integrator/recorder, unchanged physical model and task scoring.
Fixed 12-second observations retain falls. Optimized loads are proposed, never
injected. Baseline reproduction is required before either candidate trial starts.
"""
from __future__ import annotations
import argparse,copy,gzip,json,math,sys,time,traceback
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
sys.dont_write_bytecode=True
from checkpoint import HERE,require,digest,strict,ordinary,save_new,load,bind_runtime,unchanged
from balance_math import PROFILE,SOLVER
from bounded_lsq import NumericalFailure
from balance_policy import BalancePolicy
from native_probe import probe
from qualify_solver import qualify
TRIALS=(('old_bend_1000hz',.001,False,'bend_observed_1000hz'),
        ('old_bend_2000hz',.0005,False,'bend_observed_2000hz'),
        ('balance_bend_1000hz',.001,True,None),('balance_bend_2000hz',.0005,True,None))
DURATION=12.


class ObservedPolicy:
    """Compose independent physical observation with policy-vs-native telemetry."""
    def __init__(self,observer,policy):self.observer,self.policy=observer,policy;self.model=observer.model
    @property
    def states(self):return self.observer.states
    def measure(self,data,threshold):
        result=self.observer.measure(data,threshold)
        if self.policy is not None:self.policy.observe(data,result['floor_force_world_N'])
        return result
    def summary(self):return self.observer.summary()


def verified_records(root,receipt,snap):
    expected={t['label']:t for t in receipt['trials']};rows={}
    for label in ('bend_observed_1000hz','bend_observed_2000hz'):
        t=expected[label];require(t['completed'],'Old observation incomplete')
        require(t['trace_file']==label+'.jsonl.gz','Unexpected old trace name')
        path=ordinary(root,'data/mujoco_step47/'+t['trace_file']);raw=path.read_bytes()
        require(digest(raw)==t['trace_sha256'],'Retained baseline changed')
        # Retain exact input bytes for the end-of-run immutability check.
        records=[strict(x) for x in gzip.decompress(raw).splitlines()]
        require(len(records)==t['trace_samples']==t['integration_steps']+1,'Old dense clock incomplete')
        rows[label]=(t,records);snap[str(path)]=raw
    return rows


def overall(trials):
    require(len(trials)==4 and [t['label'] for t in trials]==[r[0] for r in TRIALS],'Trial coverage/order differs')
    require(all(t['prefix_reproduction']['passed'] for t in trials[:2]),'Missing old-controller reproduction')
    selected=trials[2:];good=all(t['completed'] and t['motion_verdict']['passed'] for t in selected)
    return {'status':'BOUNDED_SUPPORT_AWARE_BEND_ESTABLISHED' if good else 'SUPPORT_AWARE_BEND_NOT_ESTABLISHED',
            'passed':good,'candidate_passes':{t['label']:t['motion_verdict']['passed'] for t in selected},
            'failed_candidate_trials':[t['label'] for t in selected if not t['motion_verdict']['passed']],
            'old_failure_preserved':all(not t['motion_verdict']['passed'] for t in trials[:2]),
            'automatic_promotion':False,'impact_model_qualified':False,'approved_as_training_data':False}


def run(args):
    start=time.monotonic();rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    name=args.output_name;require(name not in ('','.','..') and all(c.isascii() and(c.isalnum() or c in '_-.') for c in name),'Unsafe output name')
    out=ordinary(root,'data/'+name);bundle=ordinary(root,'data/'+name+'_return.zip')
    require(not out.exists() and not bundle.exists(),'Outputs exist; preserve them instead of overwriting')
    require(HERE.is_relative_to(root),'Extract the package within project tools')
    print('STEP49_BIND_ACCEPTED_SUPPORT_AND_FAILED_BEND',flush=True)
    checkpoint=load(root,True);r=bind_runtime(root);snap=checkpoint.snapshot
    for k,v in r.snap.items():require(k not in snap or snap[k]==v,'Binding changed an input');snap[k]=v
    old=verified_records(root,checkpoint.fall,snap)
    policy=checkpoint.policy;xml=checkpoint.xml
    require(r.control.channels_for(r.profile)==checkpoint.prior['controller_channels'],'Motor profile changed')
    require(r.q37.build_policy(r.rig,r.profile,r.geoms,r.surface.body_capsules(r.rig),r.pp.proxy_world_points)==policy,'Collision graph changed')
    require(checkpoint.lower['plan']['references']['bend_rise']==r.lr.recipe(),'Bend reference changed')
    for key,val in r.mm.NOMINAL_LIMITS.items():require(r.control.CRITERIA[key]==val,'Original task limits changed')
    shift=checkpoint.prior['plan']['scratch_only_root_translation_z_m']
    plan={'schema':'dancemotion.support_aware_controller_comparison.v1','controller':copy.deepcopy(PROFILE),
          'numerical_solver':copy.deepcopy(SOLVER),
          'trial_plan':[{'label':label,'timestep_s':dt,'duration_s':DURATION,'candidate':candidate,'baseline':baseline} for label,dt,candidate,baseline in TRIALS],
          'maximum_integration_steps':72000,'reference':r.lr.recipe(),'maximum_fall_observation_s':DURATION,
          'original_joint_contact_limits':copy.deepcopy(r.mm.NOMINAL_LIMITS),'lower_body_limits':dict(r.lm.LIMITS),
          'com_reference_ground_alignment_z_m':shift,'joint_reference_and_scoring_unchanged':True,
          'native_actuator_damping_and_limits_unchanged':True,'model_xml_unchanged':True,
          'old_servo_retained_as_control':True,'candidate_feedback_units':'acceleration-level task frequencies; not the old torque-gain law',
          'contact_forces_are_proposals_not_applied_forces':True,'no_state_correction':True,
          'soft_contact_model_not_replaced_by_optimizer':True,'automatic_retuning':False,
          'observation_horizon_and_task_outcome_are_separate':True}
    numerical_regression=qualify()
    unchanged(snap);out.mkdir();trials=[];active=None
    try:
        save_new(out/'plan.json',plan)
        save_new(out/'captured_optimizer_regression.json',numerical_regression)
        with (out/'actuated_model.xml').open('xb') as f:f.write(xml)
        import numpy as np
        import mujoco as mj
        r.exp.check_version(mj,r.bridge)
        base=mj.MjModel.from_xml_string(r.base_xml);model=mj.MjModel.from_xml_string(xml.decode())
        mapping=r.ground.bind_physical(mj,base,r.rig,r.profile,r.geoms,r.bridge)
        channels=r.control.channels_for(r.profile)
        bindings,free=r.exp.bind_actuators(mj,np,model,base,r.rig,r.profile,mapping,channels)
        require(free==list(range(6)) and mapping[r.rig.root]['qpos_address']==0,'Pinned free-root layout changed')
        native=r.exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,r.rig,r.profile,r.geoms,r.clip,r.pp,r.ground,r.bridge,channels)
        save_new(out/'actuation_report.json',native)
        initial=copy.deepcopy(r.clip['frames'][0]['people'][0]);initial['id']='physics_dancer_001';initial['root_position'][:2]=[0.,0.]
        initial['root_position'][2]+=.001-r.pp.proxy_minimum_z(r.geoms,*r.rig.forward(initial['local_rotations'],initial['root_position']))
        reference=r.lr.bind(r.rig,r.profile,mapping,r.pp,model.nq,initial)
        original=next(t for t in checkpoint.lower['trials'] if t['label']=='bend_rise_1000hz')
        require(reference.specification()==original['reference'],'Bound target changed')
        controls=probe(mj,model,mapping,r.rig,reference,bindings,free,r.sp.derivatives,shift)
        save_new(out/'controller_native_probe.json',controls)
        for label,dt,candidate,baseline in TRIALS:
            active=label;tm=mj.MjModel.from_xml_string(xml.decode());tm.opt.timestep=dt
            tb,tf=r.exp.bind_actuators(mj,np,tm,base,r.rig,r.profile,mapping,channels)
            prefix=None
            if baseline:
                oldtrial,rows=old[baseline];prefix=r.fm.PrefixCheck(rows,dt,oldtrial['duration_s'])
            diagnostic=out/(label+'_observations.jsonl.gz');controller_file=out/(label+'_controller.jsonl.gz')
            print('STEP49_RUN',label,'same_bend=12s same_mechanics=True candidate='+str(candidate),flush=True)
            with diagnostic.open('xb') as draw,gzip.GzipFile(fileobj=draw,mode='wb',filename='',mtime=0) as dw:
                # A controller stream exists only for actual new-policy computations.
                from contextlib import ExitStack
                with ExitStack() as stack:
                    cw=None
                    if candidate:
                        raw=stack.enter_context(controller_file.open('xb'));cw=stack.enter_context(gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0))
                    ctl=BalancePolicy(mj,tm,mapping,r.rig,reference,tb,tf,r.sp.derivatives,shift,cw) if candidate else None
                    floor=int(mj.mj_name2id(tm,mj.mjtObj.mjOBJ_GEOM,'floor'))
                    original_observer=r.observer.ContactObserver(mj,np,tm,floor,policy['enabled_pairs'])
                    fall=r.fo.FallObserver(original_observer,mj,np,mapping,r.rig.root,reference,prefix,r.control.CRITERIA,initial['root_position'][2],dw)
                    observer=ObservedPolicy(fall,ctl)
                    trial=r.exp.run_trial(mj,np,tm,mapping,r.rig,r.profile,r.pp,r.ground,r.bridge,tb,tf,initial,reference,label,DURATION,True,out,
                                          check_fall=False,contact_observer=observer,control_policy=ctl)
            trial['reference']=reference.specification();trial['policy']=PROFILE['schema'] if candidate else r.control.PROFILE
            trial['fall_events']=fall.events.report(trial['duration_s'])
            trial['diagnostic_trace']={'file':diagnostic.name,'sha256':digest(diagnostic.read_bytes()),'states':trial['trace_samples']}
            if prefix is not None:
                trial['prefix_reproduction']=prefix.report();require(trial['prefix_reproduction']['passed'],'Old full recording failed to reproduce')
                require(trial['canonical_sha256']==old[baseline][0]['canonical_sha256'],'Old canonical trajectory changed')
                print('STEP49_OLD_CONTROLLER_REPRODUCED',label,'states='+str(trial['trace_samples']),flush=True)
            if candidate:
                trial['controller_metrics']=ctl.summary();require(ctl.calls==trial['trace_samples'],'Controller coverage incomplete')
                trial['controller_trace']={'file':controller_file.name,'sha256':digest(controller_file.read_bytes()),'states':ctl.calls}
            trial['independent_clearance']=r.q37.audit_canonical(out,trial,r.rig,r.upper,r.surface,policy,r.bridge)
            trial['motion_metrics']=r.tm.analyze(mj,np,tm,out,trial,reference,tb,mapping,r.bridge,None)
            trial['motion_verdict']=r.tm.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,r.mm.NOMINAL_LIMITS,None)
            trial['lower_body_metrics']=r.lm.analyze(out,trial,reference,r.bridge)
            trial['lower_body_verdict']=r.lm.verdict(trial,trial['lower_body_metrics'],reference)
            checks=trial['motion_verdict']['checks'];checks.update(trial['lower_body_verdict']['checks'])
            checks['no_recorded_fall_event']=not trial['fall_events']['fall_detected']
            trial['motion_verdict'].update(passed=all(checks.values()),status='BOUNDED_JOINT_MOTION_ESTABLISHED' if all(checks.values()) else 'JOINT_MOTION_NOT_ESTABLISHED',failed_checks=[k for k,v in checks.items() if not v])
            trial['fall_outcome']=r.fm.outcomes(trial,trial['fall_events'],trial['independent_clearance'])
            if baseline:
                require(trial['motion_verdict']['passed']==old[baseline][0]['motion_verdict']['passed'],
                        'Reproduced old trajectory changed its behavioral verdict')
            trials.append(trial);save_new(out/(label+'_evaluation.json'),trial)
            print('STEP49_RECORDED',label,trial['motion_verdict']['status'],'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
        unchanged(snap);outcome=overall(trials)
        report={'schema':plan['schema'],'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'SUPPORT_AWARE_CONTROL_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':outcome['status'],'outcome':outcome,'plan':plan,
                'model_file':'actuated_model.xml','model_sha256':digest(xml),'controller':PROFILE['schema'],'controller_channels':channels,
                'controller_channels_interpretation':'Unchanged motor routing, torque limits and native damping. Legacy torque-gain metadata is used by old-control trials only; candidate feedback is defined in plan.controller.',
                'captured_optimizer_regression':numerical_regression,
                'prior_step48_report_sha256':digest((root/'data/mujoco_step48/report.json').read_bytes()),
                'trials':trials,'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
                'input_sha256':{str(Path(k).relative_to(root)):digest(v) for k,v in snap.items()},'mujoco_version':mj.__version__,
                'elapsed_seconds':time.monotonic()-start,
                'limitations':['One fixed feedback profile on one bend; no disturbance-recovery, stepping, dance, human impact or convergence proof.',
                   'QP uses an instantaneous rigid-contact prediction with soft task objectives; native MuJoCo contacts remain compliant.',
                   'Friction pyramid is conservative. Contact-load proposals are not equal to measured floor reactions.',
                   'Self/limit constraint forces are not decision variables in the inverse-dynamics predictor; discrepancies are retained and native budgets still apply.',
                   'Native affine actuator damping is retained; ctrl compensation requests the net torque at command time, with native damping between updates.',
                   'No retuning or contact-law change. Old failed recordings remain immutable. Impact quality remains unresolved.',
                   'No rendering, training or automatic deployment.']}
        save_new(out/'report.json',report)
        with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
            for file in ('report.json','plan.json','controller_native_probe.json','actuation_report.json','captured_optimizer_regression.json'):z.write(out/file,arcname=file)
            for t in trials:
                for key in ('diagnostic_trace','controller_trace'):
                    if key in t:z.write(out/t[key]['file'],arcname=t[key]['file'])
        print('SUPPORT_AWARE_CONTROL_EXPERIMENT_COMPLETE',flush=True);print(outcome['status'],flush=True)
        print('Report:',out/'report.json',flush=True);print('Return package:',bundle,flush=True)
        return report
    except BaseException as e:
        if isinstance(e,NumericalFailure) and e.arrays:
            try:
                with (out/'rejected_problem.npz').open('xb') as f:
                    np.savez_compressed(f,**e.arrays)
                save_new(out/'optimizer_failure.json',{'error':str(e),'details':e.details,
                    'problem_file':'rejected_problem.npz','numerical_solver':SOLVER,
                    'rejected_command_applied':False})
            except Exception:
                pass
        try:save_new(out/'failure.json',{'status':'SUPPORT_AWARE_CONTROL_EXECUTION_FAILED','error_type':type(e).__name__,'error':str(e),'current_trial':active,'completed_trials':[t['label'] for t in trials],'partial_outputs_preserved':True})
        except Exception:pass
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--output-name',default='mujoco_step49_r2');a=p.parse_args()
    try:run(a)
    except Exception as e:print('STEP49_STOP:',e,flush=True);traceback.print_exc();raise SystemExit(1)
