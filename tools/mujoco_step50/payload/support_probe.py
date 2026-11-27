#!/usr/bin/env python3
"""Step48: load-aware inverse-dynamics witnesses for the ORIGINAL bend.

Zero integrated seconds. Every native data object is private analysis scratch.
No controller/physics/source replacement and no claims of a successful bend.
"""
from __future__ import annotations
import argparse,copy,gzip,hashlib,importlib,json,math,sys,time,traceback
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from support_math import (POINT_NAMES,allocate,generalized_contact,torque_accounting,
                          require,cross,WRENCH_TOL)
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SCHEMA='dancemotion.support_load_probe.v1'
DERIVATIVE_H=0.001
DURATION=12.0
SAMPLE_COUNT=1201


def digest(raw):return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:require(k not in out,'Duplicate JSON key: '+k);out[k]=v
        return out
    def bad(x):raise ValueError('Nonfinite JSON: '+x)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)


def ordinary(root,relative):
    p=Path(relative);require(not p.is_absolute() and p.parts and '..' not in p.parts,'Expected project-relative path')
    q=Path(root);require(not q.is_symlink(),'Symlink root refused')
    for part in p.parts:q/=part;require(not q.is_symlink(),'Symlink path refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve());return q


def save_new(path,obj):
    raw=(json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()
    with path.open('xb') as f:f.write(raw)


def package_check():
    raw=ordinary(HERE,'SHA256SUMS.json').read_bytes();m=strict_json(raw)
    require(m['schema']=='dancemotion.package_hashes.v1','Package schema differs')
    names={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
           and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.sh','.md') and p.name!='SHA256SUMS.json'}
    require(names==set(m['files']),'Package coverage differs')
    snap={str(HERE/'SHA256SUMS.json'):raw}
    for rel,sha in m['files'].items():
        p=ordinary(HERE,rel);b=p.read_bytes();require(digest(b)==sha,'Package changed: '+rel);snap[str(p)]=b
    return snap


def bind_shared(root):
    """Reuse the corrected shared binder, rather than invent another import graph."""
    base=ordinary(root,'tools/mujoco_step47_r2')
    for name in ('fall_study','fall_observer','fall_metrics'):
        old=sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve()==base/(name+'.py'),'Conflicting module: '+name)
    sys.path.insert(0,str(base))
    fall=importlib.import_module('fall_study');fall.package_check()
    return fall,fall.bind_shared(root)


def load_inputs(root):
    snap=package_check();check=strict_json((HERE/'checkpoint.json').read_bytes())
    def read(rel):
        p=ordinary(root,rel);b=p.read_bytes();snap[str(p)]=b;return b
    raw=read('data/mujoco_step47/report.json');require(digest(raw)==check['step47_report_sha256'],'Different Step47 checkpoint')
    prior=strict_json(raw)
    require(prior['experiment_status']=='FALL_OBSERVATION_EXPERIMENT_COMPLETE' and prior['observation_status']=='FALL_AFTERMATH_RECORDED' and prior['inputs_unchanged'] is True,'Need completed retained fall observation')
    # This is a reference/model probe, not a re-verification of historical motion.
    # Only source/configuration receipts are consumed here; no .jsonl recordings.
    for rel,sha in prior['input_sha256'].items():
        if rel.endswith(('.jsonl','.jsonl.gz')):continue
        require(digest(read(rel))==sha,'Recorded source/configuration changed: '+rel)
    lower=strict_json(read('data/mujoco_step46/report.json'))
    require(digest(snap[str(root/'data/mujoco_step46/report.json')])==prior['prior_step46_report_sha256'],'Step46 ancestry differs')
    require(lower['motion_status']=='LOWER_BODY_MOTION_NOT_ESTABLISHED','Expected preserved failed bend')
    xml=read('data/mujoco_step47/actuated_model.xml')
    require(digest(xml)==prior['model_sha256']==check['model_sha256'],'Physical model changed')
    return prior,lower,xml,snap


def derivatives(mj,np,model,reference,t,h=DERIVATIVE_H):
    """Tangent-space central differences of the ORIGINAL reference, not data fitting.

    Endpoint extension is stationary. Fixed-axis joint tracks make these tangent
    differences unambiguous for this probe. Compare h/2 independently at every t.
    """
    duration=reference.specification()['timeline']['duration_s']
    require(isinstance(duration,(int,float)) and not isinstance(duration,bool) and math.isfinite(duration) and duration>0,
            'Invalid declared reference duration')
    require(math.isfinite(t) and 0<=t<=duration and 0<h<.01,'Invalid reference derivative clock')
    q=np.asarray(reference(t),dtype=float)
    minus=np.asarray(reference(max(0.,t-h)),dtype=float)
    plus=np.asarray(reference(min(duration,t+h)),dtype=float)
    vm=np.empty(model.nv);vp=np.empty(model.nv)
    mj.mj_differentiatePos(model,vm,h,minus,q)
    mj.mj_differentiatePos(model,vp,h,q,plus)
    velocity=(vm+vp)/2;acceleration=(vp-vm)/h
    require(np.all(np.isfinite(q)) and np.all(np.isfinite(velocity)) and np.all(np.isfinite(acceleration)),'Nonfinite reference derivatives')
    return q,velocity,acceleration


def prepare(mj,np,model,q,velocity,acceleration):
    """Private data; no live physical trial exists in this program."""
    d=mj.MjData(model);d.qpos[:]=q;d.qvel[:]=velocity
    mj.mj_fwdPosition(model,d);mj.mj_fwdVelocity(model,d)
    d.qacc[:]=acceleration
    rne=np.zeros(model.nv);mj.mj_rne(model,d,1,rne)
    ma=np.zeros(model.nv);mj.mj_mulM(model,d,ma,acceleration)
    expected=ma+d.qfrc_bias
    # mj_rne excludes rotor armature, whereas the full mass matrix includes it.
    rne+=model.dof_armature*acceleration
    require(np.allclose(rne,expected,atol=1e-7,rtol=1e-10),'RNE and mass-matrix inverse dynamics disagree')
    demand=expected-d.qfrc_passive
    require(not any(d.warning[i].number for i in range(int(mj.mjtWarning.mjNWARNING))), 'Native warning in private support probe')
    require(np.all(np.isfinite(demand)) and np.array_equal(d.qpos,q) and np.array_equal(d.qvel,velocity) and float(d.time)==0.,'Scratch dynamics mutated supplied state/clock')
    return d,demand,float(np.max(np.abs(rne-expected)))


def point_data(mj,np,model,d,mapping,markers):
    points={};jacobians={}
    for name in POINT_NAMES:
        frame,local=markers[name];body=mapping[frame]['body_id']
        p=d.xpos[body]+np.asarray(d.xmat[body]).reshape(3,3)@np.asarray(local)
        j=np.zeros((3,model.nv));mj.mj_jac(model,d,j,None,p,body)
        points[name]=p.tolist();jacobians[name]=j.tolist()
    return points,jacobians


def evaluate(mj,np,model,reference,q,v,a,mapping,markers,bindings,free,control,shift_z,mu):
    q=q.copy();root_address=mapping[reference.rig.root]['qpos_address'];q[root_address+2]+=shift_z
    d,demand,rne_error=prepare(mj,np,model,q,v,a)
    root=mapping[reference.rig.root]['body_id'];R=np.asarray(d.xmat[root]).reshape(3,3)
    points,jac=point_data(mj,np,model,d,mapping,markers)
    f=demand[free[:3]].tolist();m=(R@demand[free[3:6]]).tolist();origin=d.xpos[root].tolist()
    allocation=allocate(points,f,m,origin,mu)
    accounting=None;contact_crosscheck=0.
    if allocation['forces_N'] is not None:
        g=generalized_contact(jac,allocation['forces_N'],model.nv)
        native=np.zeros(model.nv)
        for name in POINT_NAMES:
            body=mapping[markers[name][0]]['body_id']
            mj.mj_applyFT(model,d,np.asarray(allocation['forces_N'][name]),np.zeros(3),np.asarray(points[name]),body,native)
        contact_crosscheck=float(np.max(np.abs(native-np.asarray(g))))
        require(contact_crosscheck<=1e-7,'Point-force Jacobian and native generalized-force mapping disagree')
        accounting=torque_accounting(demand.tolist(),g,d.qfrc_bias.tolist(),v.tolist(),bindings,free)
        # Compare the algebra with the actual old controller on this scratch pose.
        # No candidate torque is applied, and no simulation is advanced.
        before=d.qpos.copy();vel=d.qvel.copy()
        control.apply_controller(mj,np,model,d,q,bindings);mj.mj_fwdActuation(model,d)
        old={b['name']:float(d.actuator_force[b['actuator_id']]) for b in bindings}
        require(all(abs(x['existing_zero_error_motor_torque_Nm']-old[x['actuator']])<1e-7 for x in accounting['channels']),'Existing control-law comparison differs from native telemetry')
        require(np.array_equal(before,d.qpos) and np.array_equal(vel,d.qvel) and d.time==0.,'Controller probe changed scratch state/time')
    return {'com_world_m':d.subtree_com[root].tolist(),'root_world_m':origin,
            'support_points_m':points,'required_generalized_force':demand.tolist(),
            'allocation':allocation,'torques':accounting,
            'witness_passed':bool(allocation['passed'] and accounting and accounting['passed']),
            'rne_crosscheck_max_N_or_Nm':rne_error,'force_mapping_crosscheck_max_N_or_Nm':contact_crosscheck}


def native_controls(mj,np,model,reference,mapping,markers,free,geoms,pp,shift):
    """Finite-difference contact Jacobians and independent static gravity wrench."""
    rows=[];epsilon=1e-6;root=mapping[reference.rig.root]['body_id'];ra=mapping[reference.rig.root]['qpos_address']
    mass=float(np.sum(model.body_mass));gravity=np.asarray(model.opt.gravity)
    for t in (0.,2.5,5.,7.5,12.):
        q=np.asarray(reference(t),dtype=float);q[ra+2]+=shift
        d,demand,rne_error=prepare(mj,np,model,q,np.zeros(model.nv),np.zeros(model.nv))
        points,jac=point_data(mj,np,model,d,mapping,markers)
        expected_force=-mass*gravity;expected_moment=np.cross(d.subtree_com[root]-d.xpos[root],expected_force)
        R=np.asarray(d.xmat[root]).reshape(3,3)
        wrench_error=max(float(np.max(np.abs(demand[free[:3]]-expected_force))),float(np.max(np.abs(R@demand[free[3:6]]-expected_moment))))
        require(wrench_error<1e-7,'Static free-root wrench disagrees with mass/COM gravity balance')
        max_fd=0.
        for col in range(model.nv):
            dv=np.zeros(model.nv);dv[col]=1.
            qm=q.copy();qp=q.copy();mj.mj_integratePos(model,qm,dv,-epsilon);mj.mj_integratePos(model,qp,dv,epsilon)
            dm,dp=mj.MjData(model),mj.MjData(model);dm.qpos[:]=qm;dp.qpos[:]=qp
            mj.mj_kinematics(model,dm);mj.mj_comPos(model,dm);mj.mj_kinematics(model,dp);mj.mj_comPos(model,dp)
            pm,_=point_data(mj,np,model,dm,mapping,markers);pl,_=point_data(mj,np,model,dp,mapping,markers)
            for name in POINT_NAMES:
                fd=(np.asarray(pl[name])-np.asarray(pm[name]))/(2*epsilon)
                max_fd=max(max_fd,float(np.max(np.abs(fd-np.asarray(jac[name])[:,col]))))
        require(max_fd<1e-6,'Contact Jacobian fails independent position finite differences')
        # Verify each inherited material landmark lies on a real sole mesh vertex.
        person=reference.person_at(t);person['root_position'][2]+=shift
        xyz,quat=reference.rig.forward(person['local_rotations'],person['root_position'])
        vertices={side:[v for g in geoms if g['name'].startswith('sole_'+side+'_') for v in pp.proxy_world_points(g,xyz,quat)] for side in ('left','right')}
        membership=max(min(math.dist(points[name],v) for v in vertices[name.split('_',1)[0]]) for name in POINT_NAMES)
        require(membership<1e-7,'Support landmark is not on the accepted mechanical sole')
        rows.append({'time_s':t,'static_wrench_error_N_or_Nm':wrench_error,'jacobian_finite_difference_error_m_per_generalized_coordinate':max_fd,'sole_vertex_membership_error_m':membership,'rne_error':rne_error})
    return {'status':'SUPPORT_LOAD_NATIVE_CONTROLS_VERIFIED','cases':rows,'simulation_steps':0,
            'meaning':'Private kinematics/inverse-dynamics controls, not closed-loop balance or a landed body.'}


def summarize(rows):
    require(len(rows)==SAMPLE_COUNT and all(r['sample_index']==i and abs(r['reference_time_s']-i/100.)<1e-12 for i,r in enumerate(rows)), 'Incomplete or reordered support schedule')
    result={}
    for mode in ('static','timed'):
        good=[r[mode] for r in rows];torques=[x['torques'] for x in good if x['torques'] is not None]
        result[mode]={'samples':len(good),'witnesses_found':sum(x['witness_passed'] for x in good),
                      'all_samples_have_witness':all(x['witness_passed'] for x in good),
                      'failed_times_s':[r['reference_time_s'] for r in rows if not r[mode]['witness_passed']],
                      'maximum_required_motor_limit_fraction':max((x['maximum_torque_limit_fraction'] for x in torques),default=None),
                      'maximum_existing_feedforward_difference_Nm':max((x['maximum_existing_feedforward_difference_Nm'] for x in torques),default=None),
                      'minimum_cop_rectangle_margin_m':min((x['allocation']['minimum_rectangle_margin_m'] for x in good if x['allocation']['cop_world_m'] is not None),default=None)}
    return result


def run(args):
    started=time.monotonic();rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink project refused');root=rawroot.resolve()
    require(HERE.is_relative_to(root),'Extract into this project tools directory')
    name=args.output_name;require(name and name not in ('.','..') and all(c.isascii() and(c.isalnum() or c in '_-.') for c in name),'Unsafe output name')
    out=ordinary(root,'data/'+name);bundle=ordinary(root,'data/'+name+'_return.zip')
    require(not out.exists() and not bundle.exists(),'Output exists; preserve it rather than overwrite')
    prior,failed,xml,snapshots=load_inputs(root)
    print('STEP48_BIND_RETAINED_BEND_AND_FALL',flush=True)
    fall,(lower,lower_ref,lm,shared)=bind_shared(root)
    combined,jt,tm,torso,previous,underlying=shared
    old_ref,old_metrics,response,q37,context,selection,selected,policy,selected_xml,original_xml,more=underlying
    for k,v in more.items():require(k not in snapshots or snapshots[k]==v,'Input changed during binding');snapshots[k]=v
    exp,control,observer,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface=context
    require(xml==selected_xml.encode() and control.channels_for(profile)==prior['controller_channels'],'Model/controller binding differs')
    require(lower_ref.recipe()==failed['plan']['references']['bend_rise'],'Original bend targets changed')
    bridge.ensure_unchanged(snapshots);out.mkdir()
    try:
        import mujoco as mj
        import numpy as np
        exp.check_version(mj,bridge)
        model=mj.MjModel.from_xml_string(xml.decode());base=mj.MjModel.from_xml_string(base_xml);oldmodel=mj.MjModel.from_xml_string(original_xml)
        response.verify_native(mj,np,model,oldmodel,.005)
        mapping=ground.bind_physical(mj,base,rig,profile,geoms,bridge)
        bindings,free=exp.bind_actuators(mj,np,model,base,rig,profile,mapping,control.channels_for(profile))
        require(np.array_equal(model.opt.gravity,[0.,0.,-9.81]),'This probe requires the unchanged vertical gravity')
        nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
        nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        ref=lower_ref.bind(rig,profile,mapping,pp,model.nq,nominal)
        oldtrial=next(t for t in failed['trials'] if t['label']=='bend_rise_1000hz')
        require(ref.specification()==oldtrial['reference'],'Bound original reference/anchors differ')
        z=lm.observed_pose(rig,nominal)['markers_world_m'];levels=[p[2] for p in z.values()]
        require(max(levels)-min(levels)<1e-8 and abs(levels[0]-.001)<1e-8,'Original initial sole clearance changed')
        shift=-sum(levels)/len(levels)
        floor=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'floor'))
        gids=[floor]+[int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,g['name'])) for g in geoms if g['name'].startswith('sole_')]
        require(min(gids)>=0,'Missing mechanical sole/floor')
        mu=min(float(model.geom_friction[i,0]) for i in gids)
        plan={'schema':SCHEMA,'reference':ref.specification(),'source_report_sha256':digest(snapshots[str(root/'data/mujoco_step47/report.json')]),
              'sample_rate_hz':100,'samples':SAMPLE_COUNT,'duration_s':DURATION,'simulation_steps':0,
              'modes':['static','timed'],'static':'Freeze each desired pose: qvel=qacc=0.',
              'timed':'Differentiate the original desired pose; include inertia, velocity bias and passive forces.',
              'derivative_h_s':DERIVATIVE_H,'derivative_crosscheck_h_s':DERIVATIVE_H/2,
              'derivative_velocity_difference_limit':1e-5,'derivative_acceleration_difference_limit':.005,
              'support_points':{k:[f,list(v)] for k,(f,v) in lm.MARKERS.items()},
              'scratch_only_root_translation_z_m':shift,
              'translation_reason':'Remove original 1mm initial drop clearance only in private ideal rigid-support analysis; original reference and all recordings are unchanged.',
              'contact_allocation':'One rectangular four-point bilinear normal/proportional shear witness; residual yaw is tested.',
              'friction_mu_conservative':mu,'root_actuators':False,'torque_limits_changed':False,
              'controller_changed':False,'floor_response_changed':False,'source_replacements':[],
              'interpretation':'Sufficient sampled rigid-support witness, not general feasibility/infeasibility, soft-contact equilibrium, stability, or a new movement result.'}
        save_new(out/'plan.json',plan)
        probe=native_controls(mj,np,model,ref,mapping,lm.MARKERS,free,geoms,pp,shift)
        save_new(out/'native_probe.json',probe);print(probe['status'],flush=True)
        rows=[];max_v=max_a=0.;anchor0=None
        path=out/'support_loads.jsonl.gz'
        with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as stream:
            for i in range(SAMPLE_COUNT):
                t=i/100.;q,v,a=derivatives(mj,np,model,ref,t);q2,v2,a2=derivatives(mj,np,model,ref,t,DERIVATIVE_H/2)
                require(np.array_equal(q,q2),'Derivative crosscheck changed target pose')
                vd=float(np.max(np.abs(v-v2)));ad=float(np.max(np.abs(a-a2)));max_v=max(max_v,vd);max_a=max(max_a,ad)
                stat=evaluate(mj,np,model,ref,q,np.zeros(model.nv),np.zeros(model.nv),mapping,lm.MARKERS,bindings,free,control,shift,mu)
                dyn=evaluate(mj,np,model,ref,q,v,a,mapping,lm.MARKERS,bindings,free,control,shift,mu)
                if anchor0 is None:anchor0=copy.deepcopy(stat['support_points_m'])
                require(max(math.dist(anchor0[k],stat['support_points_m'][k]) for k in POINT_NAMES)<1e-8,'Intended support points moved')
                row={'sample_index':i,'reference_time_s':t,'source_qpos_sha256':digest(json.dumps(q.tolist(),separators=(',',':')).encode()),
                     'velocity_difference_h_vs_half_h':vd,'acceleration_difference_h_vs_half_h':ad,'static':stat,'timed':dyn}
                rows.append(row);stream.write((json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
                if i%100==0 or i==SAMPLE_COUNT-1:print(f'STEP48_SUPPORT_SAMPLE {i+1}/{SAMPLE_COUNT} t={t:g}s static={stat["witness_passed"]} timed={dyn["witness_passed"]}',flush=True)
        require(max_v<=plan['derivative_velocity_difference_limit'] and max_a<=plan['derivative_acceleration_difference_limit'],'Reference derivative crosscheck exceeded its predeclared limit; do not infer dynamic feasibility')
        summary=summarize(rows);allgood=all(v['all_samples_have_witness'] for v in summary.values())
        bridge.ensure_unchanged(snapshots)
        result={'schema':SCHEMA,'status':'SUPPORT_LOAD_PROBE_COMPLETE',
                'support_status':'SAMPLED_REFERENCE_SUPPORT_WITNESSES_FOUND' if allgood else 'REFERENCE_SUPPORT_NOT_ESTABLISHED_BY_THIS_PROBE',
                'original_motion_status':'LOWER_BODY_MOTION_NOT_ESTABLISHED','new_controller_tested':False,'simulation_steps':0,
                'mujoco_version':mj.__version__,'model_sha256':digest(xml),'controller_channels':control.channels_for(profile),
                'summary':summary,'derivative_crosscheck':{'maximum_velocity_difference':max_v,'maximum_acceleration_difference':max_a,'passed':True},
                'representative_samples':{str(t):rows[round(t*100)] for t in (0.,1.,2.5,4.,5.,6.,7.5,9.,12.)},
                'sample_file':path.name,'sample_sha256':digest(path.read_bytes()),'plan':plan,
                'inputs_unchanged':True,'input_sha256':{str(Path(k).relative_to(root)):digest(v) for k,v in snapshots.items()},
                'elapsed_seconds':time.monotonic()-started,
                'limitations':['No new controller, feedback correction, integration, replay, rendering or learning.',
                'Ground forces are idealized load-allocation witnesses, not forces measured during a new simulated trial.',
                'A constant 1mm reference-only vertical offset puts sole markers on the plane; no saved/physical state is corrected.',
                'Four sole points are a conservative contact subset. No witness here is NOT proof that no admissible contact distribution exists.',
                'Static feasibility does not establish stability; timed witnesses rely on finite-difference reference derivatives and sampled checks.',
                'The unchanged soft-contact law need not realize ideal rigid point loads at zero penetration.',
                'No wrist/body contact support, stepping, recovery controller or free-root actuation.',
                'The old floor-impact budget failure remains unresolved; these results do not qualify falls as human training examples.',
                'The existing bias feedforward is compared at exact reference pose/velocity; the comparison alone does not prove the unique cause of the recorded fall.']}
        save_new(out/'report.json',result)
        with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
            for name in ('report.json','plan.json','native_probe.json','support_loads.jsonl.gz'):z.write(out/name,arcname=name)
        print('SUPPORT_LOAD_PROBE_COMPLETE',flush=True);print(result['support_status'],flush=True)
        print('No simulation performed. Original bend remains: LOWER_BODY_MOTION_NOT_ESTABLISHED',flush=True)
        print('Return package:',bundle,flush=True)
        return result
    except BaseException as e:
        try:save_new(out/'failure.json',{'status':'SUPPORT_LOAD_PROBE_EXECUTION_FAILED','error_type':type(e).__name__,'error':str(e),'simulation_steps':0,'partial_outputs_preserved':True})
        except Exception:pass
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--output-name',default='mujoco_step48');a=p.parse_args()
    try:run(a)
    except Exception as e:print('STEP48_STOP:',e,flush=True);traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':main()
