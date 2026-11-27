#!/usr/bin/env python3
"""Qualify a declared self-contact graph using the existing posture runner.

No choreography, gain changes, root support, pose repair, package install,
Blender edit or training. Failed physical outcomes are retained in the report.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

sys.dont_write_bytecode=True
from collision_policy import build_policy, add_contacts, verify_only_contacts_added, require, PAIR_SETTINGS

SELF_BUDGET_M=.005
PASSIVE_DURATION_S=.68


def bind_project(root):
    stage=root/'tools/mujoco_step36'
    for name in ('bind_existing','posture_control','experiment','contact_observations'):
        old=sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve()==stage/(name+'.py'),'Conflicting module: '+name)
    sys.path.insert(0,str(stage))
    exp=importlib.import_module('experiment');control=importlib.import_module('posture_control')
    observer=importlib.import_module('contact_observations')
    bridge,rig,pp,ground,validate,snapshots=exp.bind(root)
    clip,receipt,base_xml,profile,geoms,mass=exp.accepted_inputs(root,bridge,rig,pp,ground,validate,snapshots)
    # The same installed functions, not a second controller or integration loop.
    for directory in (stage,Path(__file__).resolve().parent):
        for p in directory.glob('*.py'):snapshots[str(p)]=p.read_bytes()
    p=exp.ordinary(root,'src/upper_phrase.py');snapshots[str(p)]=p.read_bytes()
    upper=importlib.import_module('upper_phrase');surface=importlib.import_module('surface_geometry')
    return exp,control,observer,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,snapshots,upper,surface


def prior_run(root,exp,bridge,base_xml,profile,control,snapshots):
    base=exp.ordinary(root,'data/mujoco_step36_fixed')
    rp=base/'report.json';raw=rp.read_bytes();report=bridge.strict_json(raw);snapshots[str(rp)]=raw
    require(report.get('status')=='POSTURE_HOLD_EXPERIMENT_COMPLETE' and
            report.get('standing_status')=='BOUNDED_POSTURE_HOLD_ESTABLISHED' and
            report.get('actuation_status')=='MUJOCO_ACTUATION_VERIFIED','Step 36 receipt not accepted')
    model_path=exp.ordinary(root,'data/mujoco_step36_fixed/actuated_model.xml')
    xml=model_path.read_bytes();snapshots[str(model_path)]=xml
    require(bridge.digest(xml)==report['model_sha256'] and
            xml.decode()==control.make_actuated_xml(base_xml,control.channels_for(profile)),
            'Accepted actuated model does not match unchanged generator')
    ap=exp.ordinary(root,'data/step36_arm_clearance_audit.json');araw=ap.read_bytes();audit=bridge.strict_json(araw)
    snapshots[str(ap)]=araw
    require(audit.get('status')=='ARM_CLEARANCE_AUDIT_COMPLETE' and
            audit.get('experiment_sha256')==bridge.digest(raw),'Self-intersection audit belongs to another run')
    passive=next(t for t in report['trials'] if t['label']=='passive_1000hz')
    finding=next(t for t in audit['trials'] if t['trial']=='passive_1000hz')
    require(finding['status']=='SAMPLED_OVERLAP_FOUND' and finding['minimum_gap_witness']['gap_m']<-.05,
            'Expected the captured large self-intersection witness')
    require(passive['trace_file']=='passive_1000hz.jsonl.gz','Unexpected passive trace name')
    tp=exp.ordinary(root,'data/mujoco_step36_fixed/'+passive['trace_file']);traw=tp.read_bytes()
    require(bridge.digest(traw)==passive['trace_sha256'],'Recorded passive trace changed')
    snapshots[str(tp)]=traw
    rows=[bridge.strict_json(line) for line in gzip.decompress(traw).splitlines()]
    require(len(rows)==passive['trace_samples']==passive['integration_steps']+1,'Incomplete passive trace')
    require(all(abs(r['time_seconds']-i*passive['timestep_s'])<1e-8 for i,r in enumerate(rows)),'Passive trace clock changed')
    witnesses=[]
    for item in (finding['first_sampled_overlap'],finding['minimum_gap_witness']):
        row=min(rows,key=lambda r:abs(r['time_seconds']-item['time_s']))
        require(abs(row['time_seconds']-item['time_s'])<1e-8,'Missing witness timestamp')
        witnesses.append(row)
    return report,audit,xml.decode(),witnesses


def verify_compiled_policy(mj,np,model,base,policy):
    require(model.npair==len(policy['enabled_pairs']) and base.npair==0,'Wrong explicit contact graph size')
    require(model.nexclude==0,'Unexpected body-wide collision exclusions')
    for i,p in enumerate(policy['enabled_pairs']):
        pid=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_PAIR,f'self_{i:04d}'))
        require(pid>=0,'Missing compiled pair')
        got={mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,int(model.pair_geom1[pid])),
             mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,int(model.pair_geom2[pid]))}
        require(got==set(p),'Compiled pair participants changed')
        for key,attr in [('friction','pair_friction'),('solref','pair_solref'),('solimp','pair_solimp')]:
            want=np.asarray([float(v) for v in PAIR_SETTINGS[key].split()])
            require(np.max(np.abs(getattr(model,attr)[pid]-want))<1e-14,'Compiled pair material changed: '+key)
        require(int(model.pair_dim[pid])==3 and float(model.pair_margin[pid])==0 and
                float(model.pair_gap[pid])==0,'Pair dimensions/margins changed')
    return {'status':'SELF_CONTACT_POLICY_COMPILED','enabled_pairs':model.npair,
            'excluded_pairs':len(policy['excluded_pairs']),'ground_masks_unchanged':True}


def native_collision_probe(mj,np,model,baseline,mapping,rig,profile,pp,bridge,observer_mod,policy,witnesses,upper,surface):
    """Frozen diagnostic states only; zero integration steps in this probe."""
    caps={c.name:c for c in surface.body_capsules(rig)}
    analytic_pairs=[(caps[a[8:]],caps[b[8:]]) for a,b in policy['enabled_pairs']
                    if a.startswith('surface_') and b.startswith('surface_')]
    floor=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'floor'))
    scope=policy['enabled_pairs'];checks=[];root_address=mapping[rig.root]['qpos_address']
    for label,row in [('neutral',None)]+[(f'recorded_{r["time_seconds"]:.3f}s',r) for r in witnesses]:
        data=mj.MjData(model)
        if row is not None:
            require(len(row['qpos'])==model.nq and all(math.isfinite(v) for v in row['qpos']),'Bad witness coordinates')
            data.qpos[:]=row['qpos']
        # Translation for detection-only controls removes external floor support.
        data.qpos[root_address+2]+=3.
        data.qvel[:]=0.;data.ctrl[:]=0.
        mj.mj_forward(model,data)
        obs=observer_mod.ContactObserver(mj,np,model,floor,scope)
        state=(data.qpos.copy(),data.qvel.copy(),float(data.time))
        measured=obs.measure(data,1.)
        require(np.array_equal(data.qpos,state[0]) and np.array_equal(data.qvel,state[1]) and data.time==state[2],
                'Contact observation changed diagnostic state')
        require(np.all(measured['floor_force_world_N']==0) and not measured['nonsole_floor_support'] and
                measured['active_floor_contacts']==0,'Self contact was incorrectly counted as external floor support')
        pruned,pair=obs.distances(data);full,_=obs.distances(data,prune=False)
        require(abs(pruned-full)<1e-10,'Distance broad phase discarded a closer pair')
        actual=pp.canonical_from_qpos(rig,data.qpos,mapping,profile,'diagnostic')
        positions,_=rig.forward(actual['local_rotations'],actual['root_position'])
        detected={}
        for event in measured['self_contacts']:
            key=tuple(sorted(event['pair']))
            if key not in detected or event['distance_m']<detected[key]['distance_m']:
                detected[key]=event
        penetrating=[]
        for a,b in analytic_pairs:
            gap=upper.segment_distance(positions[a.start],positions[a.end],positions[b.start],positions[b.end])-a.radius-b.radius
            if gap < -1e-5:
                key=tuple(sorted(('surface_'+a.name,'surface_'+b.name)))
                require(key in detected,'Native collision failed to detect independently overlapping pair: '+str(key))
                require(abs(detected[key]['distance_m']-gap)<1e-7,'Native and analytical capsule distances disagree')
                penetrating.append({'pair':list(key),'gap_m':gap})
        if row is None:require(not measured['self_contacts'],'Neutral assembly has unintended self contacts')
        else:
            require(penetrating and any(e['active'] for e in measured['self_contacts']),
                    'Recorded defect did not produce a self-contact reaction')
            off=mj.MjData(baseline);off.qpos[:]=data.qpos;off.qvel[:]=0;off.ctrl[:]=0;mj.mj_forward(baseline,off)
            old=observer_mod.ContactObserver(mj,np,baseline,floor,scope).measure(off,1.)
            require(not old['self_contacts'],'Old ground-only control unexpectedly produced self-contact')
            require(abs(old['self_gap_capped_m']-pruned)<1e-7,'Contact selection changed the collision surfaces')
        checks.append({'label':label,'detected_self_contacts':len(measured['self_contacts']),
            'independent_penetrating_capsule_pairs':penetrating,'floor_force_N':measured['floor_force_world_N'].tolist(),
            'minimum_gap_capped_m':pruned,'bounding_sphere_pruning_agrees':True})
    print('SELF_CONTACT_NATIVE_CONTROLS_PASS',flush=True)
    return {'status':'SELF_CONTACT_NATIVE_CONTROLS_PASS','cases':checks,'simulation_steps':0,
        'meaning':'Detection/force-accounting probes of frozen invalid poses, not valid dynamic starting states.'}


def audit_canonical(out,trial,rig,upper,surface,policy,bridge):
    path=out/trial['canonical_file'];raw=path.read_bytes()
    require(bridge.digest(raw)==trial['canonical_sha256'],'Canonical trace changed')
    rows=[bridge.strict_json(line) for line in gzip.decompress(raw).splitlines()]
    require(len(rows)==trial['canonical_samples'],'Canonical sample count differs')
    caps={c.name:c for c in surface.body_capsules(rig)}
    scopes={'original_95_arm_pairs':upper.arm_clearance_pairs(tuple(caps.values())),
        'all_enabled_capsule_pairs':[(caps[a[8:]],caps[b[8:]]) for a,b in policy['enabled_pairs']
            if a.startswith('surface_') and b.startswith('surface_')]}
    result={}
    for name,pairs in scopes.items():
        minimum=math.inf;witness=None;overlaps=0
        for row in rows:
            p=row['person'];positions,_=rig.forward(p['local_rotations'],p['root_position'])
            gap,a,b=upper.arm_clearance(positions,pairs)
            overlaps+=int(gap < -1e-9)
            if gap<minimum:minimum=gap;witness={'time_s':row['time_seconds'],'pair':[a,b]}
        result[name]={'samples':len(rows),'pairs_per_sample':len(pairs),'minimum_gap_m':minimum,
            'overlapping_samples':overlaps,'worst_witness':witness,
            'within_experimental_5mm_contact_budget':minimum>=-SELF_BUDGET_M}
    return result


def qualification_outcome(trials):
    by={t['label']:t for t in trials}
    require(len(by)==len(trials),'Duplicate trial label')
    off=by['no_selfcontact_1000hz']
    checks={'original_defect_reproduced':off['self_contact_observations']['minimum_gap_capped_m']<-.05}
    for name in ('passive_1000hz','passive_2000hz'):
        t=by[name];s=t['self_contact_observations']
        checks[name+'_completed']=t['completed'] and abs(t['duration_s']-PASSIVE_DURATION_S)<1e-8
        checks[name+'_reaction']=s['active_self_contact_samples']>0
    for name in ('passive_1000hz','passive_2000hz','hold_1000hz','hold_2000hz','tilt_forward_1000hz'):
        t=by[name];s=t['self_contact_observations']
        checks[name+'_self_gap']=s['minimum_gap_capped_m']>=-SELF_BUDGET_M
        checks[name+'_self_contact_distance']=s['minimum_self_contact_distance_m']>=-SELF_BUDGET_M
        checks[name+'_capsule_crosscheck']=all(v['within_experimental_5mm_contact_budget'] for v in t['independent_clearance'].values())
    hold_pass=all(by[n]['posture_hold']['passed'] for n in ('hold_1000hz','hold_2000hz','tilt_forward_1000hz'))
    return {'checks':checks,'self_contact_response_qualified':all(checks.values()),
        'previous_hold_cases_preserved':hold_pass,'passed':all(checks.values()) and hold_pass,
        'failed_checks':[k for k,v in checks.items() if not v]+([] if hold_pass else ['previous_hold_cases_preserved']),
        'meaning':'Bounded short passive-contact and four-second hold tests; not all poses, joint assemblies, continuous time, human anatomy or dancing.'}


def run(args):
    import mujoco as mj
    import numpy as np
    root=Path(args.project).resolve();start=time.monotonic()
    (exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,snapshots,upper,surface)=bind_project(root)
    exp.check_version(mj,bridge)
    prior,audit,old_xml,witnesses=prior_run(root,exp,bridge,base_xml,profile,control,snapshots)
    require(args.output_name and args.output_name not in ('.','..') and
            all(x.isalnum() or x in '_-.' for x in args.output_name),'Unsafe output name')
    out=exp.ordinary(root,'data/'+args.output_name);require(not out.exists(),'Output already exists; keep it and use a fresh name')
    out.mkdir()
    try:
        policy=build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points)
        all_pairs={tuple(p) for p in policy['enabled_pairs']}
        require(all(tuple(sorted(('surface_'+a.name,'surface_'+b.name))) in all_pairs
            for a,b in upper.arm_clearance_pairs(surface.body_capsules(rig))),'Original 95 arm pairs not all enabled')
        channels=control.channels_for(profile);xml=add_contacts(old_xml,policy)
        verify_only_contacts_added(old_xml,xml,policy)
        bridge.save_json_new(out/'collision_policy.json',policy)
        bridge.save_json_new(out/'qualification_criteria.json',{'self_penetration_budget_m':SELF_BUDGET_M,
            'passive_window_s':PASSIVE_DURATION_S,'hold_criteria_unchanged':control.CRITERIA,
            'scope':'Contact penetration budget is not a label-geometry tolerance; failed outcomes stay recorded.'})
        bridge.write_new(out/'actuated_model.xml',xml.encode());bridge.write_new(out/'baseline_model.xml',old_xml.encode())
        base=mj.MjModel.from_xml_string(base_xml);baseline=mj.MjModel.from_xml_string(old_xml);model=mj.MjModel.from_xml_string(xml)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge)
        bindings,root_dofs=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        native_policy=verify_compiled_policy(mj,np,model,baseline,policy)
        for row in mass['bodies']:
            bid=mapping[row['frame']]['body_id']
            require(abs(float(model.body_mass[bid])-row['mass_kg'])<1e-10 and
                np.max(np.abs(model.body_inertia[bid]-row['principal_inertia_kg_m2']))<1e-10,'Recorded mass/inertia changed')
        print(f'STEP37_SELF_CONTACT_MODEL_COMPILED enabled={model.npair} exclusions={len(policy["excluded_pairs"])}',flush=True)
        native_actuation=exp.native_actuator_probe(mj,np,model,base,mapping,bindings,root_dofs,
            rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json',native_actuation)
        native_contacts=native_collision_probe(mj,np,model,baseline,mapping,rig,profile,pp,bridge,
            observer_mod,policy,witnesses,upper,surface)
        bridge.save_json_new(out/'contact_probe_report.json',native_contacts)
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001'
        nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        target=np.asarray(pp.encode_qpos(rig,nominal,mapping,profile,model.nq))
        variants=[('no_selfcontact_1000hz',.001,PASSIVE_DURATION_S,False,False,0.),
            ('passive_1000hz',.001,PASSIVE_DURATION_S,False,True,0.),
            ('passive_2000hz',.0005,PASSIVE_DURATION_S,False,True,0.),
            ('hold_1000hz',.001,4.,True,True,0.),('hold_2000hz',.0005,4.,True,True,0.),
            ('tilt_forward_1000hz',.001,4.,True,True,-2.)]
        trials=[]
        for label,dt,duration,powered,self_contacts,angle in variants:
            trial_model=mj.MjModel.from_xml_string(xml if self_contacts else old_xml);trial_model.opt.timestep=dt
            if not powered:trial_model.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_ACTUATION)
            initial=copy.deepcopy(nominal)
            if angle:
                initial['local_rotations'][rig.root]=list(bridge.axis_angle((1.,0.,0.),math.radians(angle)))
                initial['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(initial['local_rotations'],initial['root_position']))
            floor=int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor'))
            observer=observer_mod.ContactObserver(mj,np,trial_model,floor,policy['enabled_pairs'])
            result=exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,bindings,root_dofs,
                initial,target,label,duration,powered,out,check_fall=powered,contact_observer=observer)
            result['self_contacts_enabled']=self_contacts
            result['model_file']='actuated_model.xml' if self_contacts else 'baseline_model.xml'
            result['model_sha256']=bridge.digest((xml if self_contacts else old_xml).encode())
            result['independent_clearance']=audit_canonical(out,result,rig,upper,surface,policy,bridge)
            bridge.save_json_new(out/(label+'_clearance.json'),result['independent_clearance'])
            trials.append(result)
            s=result['self_contact_observations']
            print(f'STEP37_RECORDED {label} self_force_samples={s["active_self_contact_samples"]} min_gap={s["minimum_gap_capped_m"]:.9g}m',flush=True)
        outcome=qualification_outcome(trials)
        bridge.ensure_unchanged(snapshots)
        for trial in trials:
            for file_key,hash_key in (('trace_file','trace_sha256'),('canonical_file','canonical_sha256')):
                require(bridge.digest((out/trial[file_key]).read_bytes())==trial[hash_key],'Recorded output changed')
        a,b=[next(t for t in trials if t['label']==name) for name in ('passive_1000hz','passive_2000hz')]
        report={'schema':'dancemotion.self_contact_experiment.v1','status':'POSTURE_HOLD_EXPERIMENT_COMPLETE',
            'experiment_status':'SELF_CONTACT_EXPERIMENT_COMPLETE','actuation_status':'MUJOCO_ACTUATION_VERIFIED',
            'self_contact_status':'BOUNDED_SELF_CONTACT_QUALIFIED' if outcome['passed'] else 'SELF_CONTACT_NOT_QUALIFIED',
            'standing_status':'BOUNDED_POSTURE_HOLD_ESTABLISHED' if outcome['previous_hold_cases_preserved'] else 'STANDING_NOT_ESTABLISHED',
            'mujoco_version':mj.__version__,'prior_report_sha256':bridge.digest(snapshots[str(root/'data/mujoco_step36_fixed/report.json')]),
            'prior_audit_sha256':bridge.digest(snapshots[str(root/'data/step36_arm_clearance_audit.json')]),
            'model_file':'actuated_model.xml','model_sha256':bridge.digest(xml.encode()),'inputs_unchanged':True,
            'criteria':control.CRITERIA,'controller':control.PROFILE,'controller_channels':channels,
            'actuation_probe':native_actuation,'contact_policy_check':native_policy,'contact_probe':native_contacts,
            'qualification':outcome,'trials':trials,'simulation_steps':sum(t['integration_steps'] for t in trials),
            'passive_timestep_comparison':{'final_com_difference_m':math.dist(a['final_com_m'],b['final_com_m']),
                'meaning':'Two-step sensitivity, not a convergence proof'},'elapsed_seconds':time.monotonic()-start,
            'implementation_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:bridge.digest(v)
                for p,v in snapshots.items() if p.endswith('.py')},
            'limitations':policy['limitations']+[
                'Only one mechanical mannequin. Engineering masses, limits and contacts are not anthropometric calibration.',
                'Passive comparisons cover 0.68 seconds, holds four seconds; no long-term or general stability claim.',
                'Native distance checks inspect every integration state; canonical capsule crosschecks sample 100 Hz.',
                'No pose repair, stronger controller, root support, new choreography, Blender export or training.',
                'The baseline trial uses baseline_model.xml, not the self-contact model; existing hold/passive replay selects the contact-on trials.',
                'Negative gaps are retained. The 5 mm experimental contact budget is not a production surface/label error allowance.']}
        bridge.save_json_new(out/'report.json',report)
        print('SELF_CONTACT_EXPERIMENT_COMPLETE',flush=True);print(report['self_contact_status'],flush=True)
        print('Report:',out/'report.json',flush=True)
        return report
    except BaseException as error:
        try:bridge.save_json_new(out/'failure.json',{'status':'STEP37_EXECUTION_FAILED','error_type':type(error).__name__,
            'error':str(error),'partial_outputs_preserved':True})
        except Exception:pass
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='mujoco_step37')
    try:run(p.parse_args())
    except Exception as error:
        print('STEP37_STOP:',error,file=sys.stderr,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
