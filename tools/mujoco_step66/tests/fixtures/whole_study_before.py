#!/usr/bin/env python3
"""Step50: one accepted support-aware policy, component transfer, whole-body motion.

No alternate controller, integration loop, force injection, output correction,
retuning or automatic promotion. Every physical trial starts independently and
runs continuously to its fixed horizon unless an integrity check stops it.
"""
from __future__ import annotations
import argparse, copy, gzip, json, sys, time, traceback
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
sys.dont_write_bytecode=True
from whole_checkpoint import HERE,require,digest,strict,ordinary,save_new,valid_name,load,bind_runtime,unchanged,snapshot_loaded


def combine_verdict(base, lower, events):
    """Composition of measurement requirements, not a replacement scoring path."""
    verdict=copy.deepcopy(base);checks=verdict['checks']
    if lower is not None:
        require(not set(checks).intersection(lower['checks']), 'Duplicate observation requirement')
        checks.update(lower['checks'])
    checks['no_recorded_fall_event']=not events['fall_detected']
    verdict.update(passed=all(checks.values()),
        status='BOUNDED_JOINT_MOTION_ESTABLISHED' if all(checks.values()) else 'JOINT_MOTION_NOT_ESTABLISHED',
        failed_checks=[k for k,v in checks.items() if not v])
    return verdict


def overall(trials, plan):
    require([t['label'] for t in trials]==[p['label'] for p in plan], 'Trial coverage/order incomplete')
    groups={g:[] for g in ('regression','transfer','combined')}
    for trial,item in zip(trials,plan):
        good=bool(trial['completed'] and trial['motion_verdict']['passed'])
        if item['group']=='regression':
            require(trial['prefix_reproduction']['passed'],'Accepted bend did not reproduce')
        groups[item['group']].append((trial['label'],good))
    require(all(groups.values()),'Missing experiment group')
    group_passes={g:all(ok for _,ok in rows) for g,rows in groups.items()}
    passed=all(group_passes.values())
    return {'status':'BOUNDED_WHOLE_BODY_COORDINATION_ESTABLISHED' if passed else 'WHOLE_BODY_COORDINATION_NOT_ESTABLISHED',
            'passed':passed,'group_passes':group_passes,
            'trial_passes':{t['label']:bool(t['completed'] and t['motion_verdict']['passed']) for t in trials},
            'failed_trials':[t['label'] for t in trials if not t['completed'] or not t['motion_verdict']['passed']],
            'one_controller_for_every_trial':True,'automatic_promotion':False,
            'impact_model_qualified':False,'approved_as_training_data':False,
            'meaning':'Two mirrored fixed-stance whole-body schedules; not stepping, arbitrary choreography, or human biomechanics.'}


def baseline_records(root, prior, snapshot):
    rows={}
    for label in ('balance_bend_1000hz','balance_bend_2000hz'):
        matches=[t for t in prior['trials'] if t['label']==label]
        require(len(matches)==1,'Accepted bend trial missing/duplicated');trial=matches[0]
        require(trial['completed'] and trial['motion_verdict']['passed'],'Bend baseline was not accepted')
        require(trial['trace_file']==label+'.jsonl.gz','Unexpected baseline trace path')
        path=ordinary(root,'data/mujoco_step49_r2/'+trial['trace_file']);raw=path.read_bytes()
        require(digest(raw)==trial['trace_sha256'],'Accepted bend recording changed')
        values=[strict(line) for line in gzip.decompress(raw).splitlines()]
        require(len(values)==trial['trace_samples']==trial['integration_steps']+1,'Baseline clock incomplete')
        snapshot[str(path)]=raw;rows[label]=(trial,values)
    return rows


def review_packet(out,bundle,trials):
    """Full canonical states + explicitly sampled telemetry; dense originals stay local."""
    manifest={'schema':'dancemotion.step50.review_packet.v1','files':{},'telemetry_scope':'100 Hz rows selected from full native streams; not every integration state or all extrema.'}
    with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as archive:
        for name in ('report.json','plan.json','actuation_report.json','controller_native_probe.json',
                     'relative_orientation_probe.json','target_geometry.json','captured_optimizer_regression.json'):
            raw=(out/name).read_bytes();archive.writestr(name,raw)
            manifest['files'][name]={'sha256':digest(raw),'representation':'complete_file'}
        for trial in trials:
            name=trial['canonical_file'];raw=(out/name).read_bytes()
            require(digest(raw)==trial['canonical_sha256'],'Canonical output changed before packaging')
            archive.writestr(name,raw);manifest['files'][name]={'sha256':digest(raw),'representation':'complete_100Hz_canonical_recording','samples':trial['canonical_samples']}
            stride=round(.01/trial['timestep_s'])
            require(stride>0 and abs(stride*trial['timestep_s']-.01)<1e-12,'Review clock not an exact native subset')
            for key in ('diagnostic_trace','controller_trace'):
                entry=trial[key];raw=(out/entry['file']).read_bytes()
                require(digest(raw)==entry['sha256'],'Telemetry changed before packaging')
                selected=[];count=0
                for line in gzip.decompress(raw).splitlines():
                    row=strict(line);require(row['integration_index']==count,'Telemetry clock changed')
                    if count%stride==0 or count==trial['integration_steps']:selected.append(line)
                    count+=1
                require(count==entry['states']==trial['trace_samples'],'Telemetry coverage changed')
                name=entry['file'].removesuffix('.jsonl.gz')+'_review_100hz.jsonl.gz'
                content=gzip.compress(b'\n'.join(selected)+b'\n',mtime=0)
                archive.writestr(name,content)
                manifest['files'][name]={'sha256':digest(content),'representation':'sampled_native_rows',
                    'source_file':entry['file'],'source_sha256':entry['sha256'],'source_samples':count,
                    'selected_samples':len(selected),'native_stride':stride,'original_timestamps_retained':True}
        raw=(json.dumps(manifest,indent=2,allow_nan=False)+'\n').encode();archive.writestr('review_manifest.json',raw)
    save_new(out/'review_manifest.json',manifest)
    return manifest


def run(args):
    started=time.monotonic();rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    name=valid_name(args.output_name);out=ordinary(root,'data/'+name);bundle=ordinary(root,'data/'+name+'_return.zip')
    require(not out.exists() and not bundle.exists(),'Outputs exist; preserve them, do not overwrite')
    require(HERE.is_relative_to(root),'Extract the package inside project tools')
    print('STEP50_BIND_ACCEPTED_SUPPORT_AWARE_BEND',flush=True)
    cp=load(root,True);r=bind_runtime(root);snapshot=cp.snapshot
    for path,raw in r.snap.items():
        require(path not in snapshot or snapshot[path]==raw,'Binding changed an input');snapshot[path]=raw
    import whole_reference as wr
    baseline=baseline_records(root,cp.prior,snapshot)
    snapshot_loaded(root,snapshot)
    require(r.control.channels_for(r.profile)==cp.prior['controller_channels'],'Motor routing/damping/limits changed')
    require(r.bm.PROFILE==cp.prior['plan']['controller'] and r.bm.SOLVER==cp.prior['plan']['numerical_solver'],'Accepted control/solver profile changed')
    require(r.mm.NOMINAL_LIMITS==cp.prior['plan']['original_joint_contact_limits'] and r.lm.LIMITS==cp.prior['plan']['lower_body_limits'],'Acceptance limits changed')
    policy=cp.policy
    require(r.q37.build_policy(r.rig,r.profile,r.geoms,r.surface.body_capsules(r.rig),r.pp.proxy_world_points)==policy,'Collision graph changed')
    shift=cp.prior['plan']['com_reference_ground_alignment_z_m'];schedule=wr.plan_trials()
    plan={'schema':'dancemotion.support_aware_whole_body_experiment.v1','trial_plan':schedule,
          'controller':copy.deepcopy(r.bm.PROFILE),'numerical_solver':copy.deepcopy(r.bm.SOLVER),
          'references':wr.references(),'maximum_integration_steps':sum(round(p['duration_s']/p['timestep_s']) for p in schedule),
          'original_joint_contact_limits':copy.deepcopy(r.mm.NOMINAL_LIMITS),'lower_body_limits':dict(r.lm.LIMITS),
          'com_reference_ground_alignment_z_m':shift,'leg_track_retiming':False,'leg_neutral_tail_extension_s':2.,
          'final_recovery_window':'Last second of each complete declared timeline',
          'same_policy_for_upper_and_lower_body':True,'model_xml_unchanged':True,'automatic_retuning':False,
          'observation_horizon_and_task_outcome_are_separate':True,
          'return_packet':'Complete canonical recordings plus 100 Hz diagnostic/controller rows. All dense native originals stay local.'}
    qualify=r.qualifier.qualify();unchanged(snapshot);out.mkdir();trials=[];active=None
    try:
        save_new(out/'plan.json',plan);save_new(out/'captured_optimizer_regression.json',qualify)
        with (out/'actuated_model.xml').open('xb') as stream:stream.write(cp.xml)
        import mujoco as mj
        import numpy as np
        r.exp.check_version(mj,r.bridge)
        base=mj.MjModel.from_xml_string(r.base_xml);model=mj.MjModel.from_xml_string(cp.xml.decode())
        mapping=r.ground.bind_physical(mj,base,r.rig,r.profile,r.geoms,r.bridge)
        channels=r.control.channels_for(r.profile)
        bindings,free=r.exp.bind_actuators(mj,np,model,base,r.rig,r.profile,mapping,channels)
        require(free==list(range(6)) and mapping[r.rig.root]['qpos_address']==0,'Free-root layout changed')
        native=r.exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,r.rig,r.profile,r.geoms,r.clip,r.pp,r.ground,r.bridge,channels)
        save_new(out/'actuation_report.json',native)
        initial=copy.deepcopy(r.clip['frames'][0]['people'][0]);initial['id']='physics_dancer_001';initial['root_position'][:2]=[0.,0.]
        initial['root_position'][2]+=.001-r.pp.proxy_minimum_z(r.geoms,*r.rig.forward(initial['local_rotations'],initial['root_position']))
        refs=wr.bind_all(r,mapping,model.nq,initial)
        for trial,_ in baseline.values():require(refs['bend_regression'].specification()==trial['reference'],'Accepted bound bend target changed')
        for side in ('left','right'):
            previous=next(t for t in cp.upper['trials'] if t['label']==side+'_lead_turn_1000hz')
            wr.verify_upper_binding(refs['upper_'+side],previous['reference'])
        geometry={name:r.jt.geometry(ref,r.geoms,r.upper,r.surface,policy) for name,ref in refs.items()}
        geometry['components']=wr.verify_components(r,refs,cp.upper,cp.lower)
        geometry['mirrors']=wr.verify_mirrors(r,refs)
        geometry['relative_measurements']={n:r.tm.relative_probe(ref) for n,ref in refs.items() if n!='bend_regression'}
        save_new(out/'target_geometry.json',geometry)
        print('STEP50_WHOLE_BODY_TARGET_GEOMETRY_VERIFIED',flush=True)
        relprobe=r.torso.native_relative_probe(mj,np,model,mapping,r.rig,r.profile,r.pp,initial)
        save_new(out/'relative_orientation_probe.json',relprobe)
        controls=r.native.probe(mj,model,mapping,r.rig,refs['bend_regression'],bindings,free,r.sp.derivatives,shift)
        # Zero-step clock/mapping checks cover late samples of every 14-second reference.
        late=[]
        for name,ref in refs.items():
            duration=ref.specification()['timeline']['duration_s']
            for t in (0.,3.,5.,9.,duration-1.,duration):
                q,v,a=r.sp.derivatives(mj,np,model,ref,t)
                scratch=mj.MjData(model);scratch.qpos[:]=q;mj.mj_kinematics(model,scratch)
                person=ref.person_at(t)
                r.bridge.compare_world(r.rig.forward(person['local_rotations'],person['root_position']),r.bridge.read_world(scratch,mapping),'Step50 reference clock/pose')
                require(float(scratch.time)==0. and np.array_equal(scratch.qpos,q),'Reference probe advanced or repaired state')
                late.append({'reference':name,'time_s':t,'maximum_desired_velocity':float(np.max(np.abs(v))),
                             'maximum_desired_acceleration':float(np.max(np.abs(a)))})
        controls['declared_clock_pose_checks']=late;save_new(out/'controller_native_probe.json',controls)
        for item in schedule:
            label=item['label'];active=label;reference=refs[item['reference']];duration=item['duration_s'];dt=item['timestep_s']
            require(reference.specification()['timeline']['duration_s']==duration,'Trial/reference clock mismatch')
            if item['group']!='regression':
                require(len(trials)>=2 and all(t['prefix_reproduction']['passed'] for t in trials[:2]),'Both accepted-bend regressions must reproduce first')
            tm=mj.MjModel.from_xml_string(cp.xml.decode());tm.opt.timestep=dt
            tb,tf=r.exp.bind_actuators(mj,np,tm,base,r.rig,r.profile,mapping,channels)
            prefix=None;oldtrial=None
            if item['baseline_label']:
                oldtrial,rows=baseline[item['baseline_label']];prefix=r.fm.PrefixCheck(rows,dt,oldtrial['duration_s'])
            diagnostic=out/(label+'_observations.jsonl.gz');controller_path=out/(label+'_controller.jsonl.gz')
            print(f'STEP50_RUN {label} group={item["group"]} duration={duration:g}s dt={dt:g} one_policy=True',flush=True)
            with ExitStack() as stack:
                dr=stack.enter_context(diagnostic.open('xb'));dw=stack.enter_context(gzip.GzipFile(fileobj=dr,mode='wb',filename='',mtime=0))
                cr=stack.enter_context(controller_path.open('xb'));cw=stack.enter_context(gzip.GzipFile(fileobj=cr,mode='wb',filename='',mtime=0))
                ctl=r.bp.BalancePolicy(mj,tm,mapping,r.rig,reference,tb,tf,r.sp.derivatives,shift,cw)
                floor=int(mj.mj_name2id(tm,mj.mjtObj.mjOBJ_GEOM,'floor'))
                contacts=r.observer.ContactObserver(mj,np,tm,floor,policy['enabled_pairs'])
                fall=r.fo.FallObserver(contacts,mj,np,mapping,r.rig.root,reference,prefix,r.control.CRITERIA,initial['root_position'][2],dw)
                observer=r.oldstudy.ObservedPolicy(fall,ctl)
                trial=r.exp.run_trial(mj,np,tm,mapping,r.rig,r.profile,r.pp,r.ground,r.bridge,tb,tf,initial,reference,label,duration,True,out,
                                      check_fall=False,contact_observer=observer,control_policy=ctl)
            trial['reference']=reference.specification();trial['group']=item['group'];trial['policy']=r.bm.PROFILE['schema']
            trial['fall_events']=fall.events.report(trial['duration_s'])
            trial['diagnostic_trace']={'file':diagnostic.name,'sha256':digest(diagnostic.read_bytes()),'states':trial['trace_samples']}
            trial['controller_metrics']=ctl.summary();require(ctl.calls==trial['trace_samples'],'Controller coverage incomplete')
            trial['controller_trace']={'file':controller_path.name,'sha256':digest(controller_path.read_bytes()),'states':ctl.calls}
            trial['independent_clearance']=r.q37.audit_canonical(out,trial,r.rig,r.upper,r.surface,policy,r.bridge)
            rel=r.tm.relative_probe(reference) if item['group']!='regression' else None
            trial['motion_metrics']=r.tm.analyze(mj,np,tm,out,trial,reference,tb,mapping,r.bridge,rel)
            verdict=r.tm.verdict(trial,trial['motion_metrics'],trial['independent_clearance'],reference,r.mm.NOMINAL_LIMITS,rel)
            lower=None
            if item['group']!='transfer':
                trial['lower_body_metrics']=r.lm.analyze(out,trial,reference,r.bridge)
                lower=r.lm.verdict(trial,trial['lower_body_metrics'],reference);trial['lower_body_verdict']=lower
            trial['motion_verdict']=combine_verdict(verdict,lower,trial['fall_events'])
            quality=r.fm.outcomes(trial,trial['fall_events'],trial['independent_clearance'])
            quality['recording_is_a_successful_declared_motion']=quality.pop('recording_is_a_successful_bend')
            trial['observation_quality']=quality
            if prefix is not None:
                trial['prefix_reproduction']=prefix.report()
                require(trial['prefix_reproduction']['passed'] and trial['canonical_sha256']==oldtrial['canonical_sha256'],'Accepted bend recording did not reproduce')
                require(trial['motion_verdict']==oldtrial['motion_verdict'],'Accepted bend verdict changed')
                print('STEP50_ACCEPTED_BEND_REPRODUCED',label,'states='+str(trial['trace_samples']),flush=True)
            trials.append(trial);save_new(out/(label+'_evaluation.json'),trial)
            print('STEP50_RECORDED',label,trial['motion_verdict']['status'],'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
        unchanged(snapshot);result=overall(trials,schedule)
        report={'schema':plan['schema'],'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','experiment_status':'WHOLE_BODY_COORDINATION_EXPERIMENT_COMPLETE',
                'actuation_status':native['status'],'motion_status':result['status'],'outcome':result,'plan':plan,
                'model_file':'actuated_model.xml','model_sha256':digest(cp.xml),'controller':r.bm.PROFILE['schema'],'controller_channels':channels,
                'controller_channels_interpretation':cp.prior['controller_channels_interpretation'],
                'prior_step49_r2_report_sha256':digest((root/'data/mujoco_step49_r2/report.json').read_bytes()),
                'trials':trials,'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
                'input_sha256':{str(Path(k).relative_to(root)):digest(v) for k,v in snapshot.items()},'mujoco_version':mj.__version__,
                'elapsed_seconds':time.monotonic()-started,
                'limitations':['One mannequin, two mirrored 14-second fixed-stance schedules. No stepping, single-support, perturbation-recovery or general dance claim.',
                    'Original compliant contacts and uncalibrated impact mechanics are unchanged; no human-fall or training-data qualification.',
                    'Proposed contact forces are model predictions, never external applied support. Actual contact and motor output are recorded.',
                    'The support-aware controller, numerical solver, weights and limits are unchanged. Only reference clock plumbing and final measurement-window selection are generalized.',
                    'Dense native scoring is retained locally; the return packet contains complete 100 Hz canonical states and explicitly sampled telemetry, not every dense solver problem.',
                    'No Blender rendering or automatic deployment.']}
        save_new(out/'report.json',report);review_packet(out,bundle,trials)
        print('WHOLE_BODY_COORDINATION_EXPERIMENT_COMPLETE',flush=True);print(result['status'],flush=True)
        print('Report:',out/'report.json',flush=True);print('Return package:',bundle,flush=True)
        return report
    except BaseException as exc:
        if isinstance(exc,r.solver.NumericalFailure) and exc.arrays:
            try:
                with (out/'rejected_problem.npz').open('xb') as stream:np.savez_compressed(stream,**exc.arrays)
                save_new(out/'optimizer_failure.json',{'error':str(exc),'details':exc.details,'current_trial':active,'rejected_command_applied':False})
            except Exception as secondary:print('Could not write optimizer sidecar:',secondary,file=sys.stderr)
        try:save_new(out/'failure.json',{'status':'WHOLE_BODY_COORDINATION_EXECUTION_FAILED','error_type':type(exc).__name__,'error':str(exc),
                                      'current_trial':active,'completed_trials':[t['label'] for t in trials],'partial_outputs_preserved':True})
        except Exception as secondary:print('Could not write failure sidecar:',secondary,file=sys.stderr)
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',default='.');parser.add_argument('--output-name',default='mujoco_step50')
    try:run(parser.parse_args())
    except Exception as exc:print('STEP50_STOP:',exc,flush=True);traceback.print_exc();raise SystemExit(1)
