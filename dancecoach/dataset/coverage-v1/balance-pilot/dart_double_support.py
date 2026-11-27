"""Drive DART's upper-body phrase from a loaded double-support posture and audit the original source."""
import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from contact_inverse import plan_forces,terminal_equilibrium,MissingTerminalEquilibrium
from dart_physics import audit
from omni_alignment import HERE,run
from world_reference import BODIES,reference,calibrated_head


UPPER=('lumbar','thoracic','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')


def enforce_ranges(model,pose,joints):
    for joint in joints:
        if not joint.limited[0]:
            continue
        idx=int(joint.qposadr[0])
        low,high=joint.range
        if joint.type[0]==mj.mjtJoint.mjJNT_HINGE:
            pose[idx]=np.clip(pose[idx],low+.015,high-.015)
        elif joint.type[0]==mj.mjtJoint.mjJNT_BALL:
            r=Rotation.from_quat(pose[idx:idx+4],scalar_first=True).as_rotvec()
            angle=np.linalg.norm(r)
            if angle>high-.015:
                pose[idx:idx+4]=Rotation.from_rotvec(r*(high-.015)/angle).as_quat(scalar_first=True)


class PelvisPitch:
    """Pitch the pelvis about the hip centers while keeping both leg chains in place."""
    def __init__(self, model, seed):
        d=mj.MjData(model)
        d.qpos[:]=seed
        mj.mj_kinematics(model,d)
        self.root=seed[:3].copy()
        self.orientation=Rotation.from_quat(seed[3:7],scalar_first=True)
        hips=[model.body('body_'+side+'_hip').id for side in ('left','right')]
        self.center=d.xpos[hips].mean(axis=0)
        axis=d.xpos[hips[1]]-d.xpos[hips[0]]
        self.axis=axis/np.linalg.norm(axis)
        self.ray=self.project(d.xpos[model.body('body_lumbar').id]-self.center)
        self.hips=[]
        for side,body in zip(('left','right'),hips,strict=True):
            joint=model.joint('joint_'+side+'_hip')
            addr=int(joint.qposadr[0])
            self.hips.append((addr,Rotation.from_quat(seed[addr:addr+4],scalar_first=True),
                              Rotation.from_matrix(d.xmat[body].reshape(3,3))))

    def project(self, vector):
        return vector-self.axis*np.dot(self.axis,vector)

    def apply(self, pose, target):
        goal=self.project(target-self.center)
        angle=np.arctan2(np.dot(self.axis,np.cross(self.ray,goal)),np.dot(self.ray,goal))
        delta=Rotation.from_rotvec(self.axis*angle)
        pose[:3]=self.center+delta.apply(self.root-self.center)
        pose[3:7]=(delta*self.orientation).as_quat(scalar_first=True)
        for addr,original,world in self.hips:
            pose[addr:addr+4]=(original*world.inv()*delta.inv()*world).as_quat(scalar_first=True)


def plan_upper(m,seed,targets,bounded,pitch=False):
    # Keep the installed lower-body posture for this planted-foot trial.
    # The free root and all joints evolve under torque during physical execution.
    ids=[m.body('body_'+name).id for name in BODIES]
    dofs=[]
    joints=[m.joint('joint_'+n) for n in UPPER]
    for name in UPPER:
        j=m.joint('joint_'+name)
        dofs.extend(range(j.dofadr[0],j.dofadr[0]+(3 if j.type[0]==mj.mjtJoint.mjJNT_BALL else 1)))
    data=mj.MjData(m)
    data.qpos[:]=seed
    pelvis=PelvisPitch(m,seed) if pitch else None
    poses=[seed.copy()]
    jac=np.empty((len(ids),3,m.nv))
    for target in targets[1:]:
        if pelvis is not None:
            pelvis.apply(data.qpos,target[3])
        for _ in range(12):
            mj.mj_kinematics(m,data)
            mj.mj_comPos(m,data)
            for k,body in enumerate(ids):
                mj.mj_jacBody(m,data,jac[k],None,body)
            J=jac[:,:,dofs].reshape(-1,len(dofs))
            error=(target-data.xpos[ids]).ravel()
            dq=np.zeros(m.nv)
            dq[dofs]=np.linalg.solve(J.T@J+.003*np.eye(len(dofs)),J.T@error)
            mj.mj_integratePos(m,data.qpos,dq,min(1,.04/max(1e-10,np.max(abs(dq)))))
            if bounded:
                enforce_ranges(m,data.qpos,joints)
            if np.max(abs(dq))<1e-5:break
        poses.append(data.qpos.copy())
    return np.array(poses)


def plan_whole_body(model, seed, targets):
    data=mj.MjData(model)
    data.qpos[:]=seed
    mj.mj_fwdPosition(model,data)
    ids=[model.body('body_'+n).id for n in BODIES]
    ankles=[ids[7],ids[8]]
    feet=data.xpos[ankles].copy()
    rotations=Rotation.from_matrix(data.xmat[ankles].reshape(2,3,3))
    toes=[model.joint('joint_'+s+'_mtp').dofadr[0] for s in ('left','right')]
    dofs=np.setdiff1d(np.arange(model.nv),toes)
    joints=[model.joint(j) for j in range(model.njnt) if model.jnt_limited[j] and model.jnt_dofadr[j] in dofs]
    landmark_jac=np.empty((len(ids),3,model.nv))
    foot_jac=np.empty((2,3,model.nv))
    frames=[seed.copy()]
    for target in targets[1:]:
        for _ in range(16):
            mj.mj_fwdPosition(model,data)
            for i,body in enumerate(ids):
                mj.mj_jacBody(model,data,landmark_jac[i],None,body)
            for i,body in enumerate(ankles):
                mj.mj_jacBody(model,data,None,foot_jac[i],body)
            current=Rotation.from_matrix(data.xmat[ankles].reshape(2,3,3))
            # Both installed shoes each supply a six-dimensional support constraint.
            J=np.vstack([landmark_jac.reshape(-1,model.nv),
                         60*landmark_jac[[7,8]].reshape(6,model.nv),15*foot_jac.reshape(6,model.nv)])[:,dofs]
            err=np.r_[(target-data.xpos[ids]).ravel(),60*(feet-data.xpos[ankles]).ravel(),
                      15*(rotations*current.inv()).as_rotvec().ravel()]
            dq=np.zeros(model.nv)
            dq[dofs]=np.linalg.solve(J.T@J+.012*np.eye(len(dofs)),J.T@err)
            mj.mj_integratePos(model,data.qpos,dq,min(1.,.035/max(1e-10,np.max(abs(dq)))))
            enforce_ranges(model,data.qpos,joints)
            if np.max(abs(dq))<1e-5:break
        frames.append(data.qpos.copy())
    return np.array(frames)


def mode_name(bounded,use_legs,sigma,pitch=False,arm_detail=False,arm_start_sigma=None,contact_method=None,hand_clearance=False):
    name='double-support-whole-body' if use_legs else ('double-support-bounded' if bounded else 'double-support')
    if pitch:
        name+='-pelvis-pitch'
    if arm_detail:
        name+='-arm-detail'
    if sigma!=1.5:
        name+=f'-smooth{sigma:g}'
    if arm_start_sigma is not None:
        name+=f'-arm-start{arm_start_sigma:g}'
    if contact_method:
        name+='-'+contact_method
    return name+'-hand-clearance' if hand_clearance else name


def rehearsal_offset(folder,src,rig,model,times,target):
    """Use the previous actuated replay to correct repeatable Cartesian tracking error."""
    old=json.loads((folder/'report.json').read_text())
    if Path(old['source'])!=src or Path(old['rig'])!=rig:
        raise ValueError('A rehearsal must use the same source and physical rig')
    with np.load(folder/'native-poses.npz') as f:
        ticks,states=f['time_s'],f['qpos']
    ids=[model.body('body_'+n).id for n in BODIES]
    data=mj.MjData(model)
    before=np.searchsorted(ticks,times,side='right')-1
    after=np.minimum(before+1,len(ticks)-1)
    actual=np.empty_like(target)
    for i,(lo,hi) in enumerate(zip(before,after,strict=True)):
        data.qpos[:]=states[lo]
        mj.mj_kinematics(model,data)
        first=data.xpos[ids].copy()
        data.qpos[:]=states[hi]
        mj.mj_kinematics(model,data)
        frac=(times[i]-ticks[lo])/model.opt.timestep
        actual[i]=first+frac*(data.xpos[ids]-first)
    error=target-actual
    correction=.8*gaussian_filter1d(error,.7,axis=0,mode='nearest')
    length=np.linalg.norm(correction,axis=-1,keepdims=True)
    correction*=np.minimum(1.,.008/np.maximum(length,1e-12))
    phase=np.clip(times/.15,0,1)
    correction*=(phase**3*(10-15*phase+6*phase**2))[:,None,None]
    return correction,error


def trial(row,bounded,use_legs,sigma,pitch=False,arm_detail=False,rehearsal=0,arm_start_sigma=None,contact_method=None,hand_clearance=False,output_bank=None,mass_rig=None):
    src=HERE/row['source']
    control=HERE/row['trial']
    r=json.loads((control/'report.json').read_text())
    output_bank=control.parents[2] if output_bank is None else output_bank
    if Path(r['source'])!=src:
        # The installed state and its one world registration depend on the first source pose.
        with np.load(Path(r['source'])/'motion.npz') as first,np.load(src/'motion.npz') as sibling:
            np.testing.assert_array_equal(first['positions_y_up'][:2],sibling['positions_y_up'][:2])
    mode=mode_name(bounded,use_legs,sigma,pitch,arm_detail,arm_start_sigma,contact_method,hand_clearance)
    parent_mode=mode if rehearsal<=1 else mode+f'-rehearsal{rehearsal-1}'
    if rehearsal:
        mode+=f'-rehearsal{rehearsal}'
    out=output_bank/mode/src.parent.name/row['build']
    out.mkdir(parents=True,exist_ok=True)
    model_path=Path(r['rig']) if mass_rig is None else mass_rig
    m=mj.MjModel.from_xml_path(str(model_path/'actuated_model.xml'))
    with np.load(control/'trajectory.npz') as f:
        initial=f['source_qpos'][0]
    if bounded:
        enforce_ranges(m,initial,[m.joint('joint_'+n) for n in UPPER])
    try:
        installed,ctrl=terminal_equilibrium(m,initial)
    except MissingTerminalEquilibrium as exc:
        return dict(source=row['source'],build=row['build'],rejection=str(exc))
    with np.load(src/'motion.npz') as f:
        rate=json.loads((src/'generation.json').read_text())['fps']
        times,target=reference(m,f['positions_y_up'],rate)
    ray=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    target[:,13]=calibrated_head(m,target,ray)
    # Keep the generated registration fixed. The equilibrium installation is
    # a physical displacement and counts in the error against the source.
    shift=r['installation_vertical_shift_m']
    target[:,:,2]+=shift
    smooth=gaussian_filter1d(target,sigma,axis=0,mode='nearest') if sigma else target.copy()
    if arm_detail:
        # Preserve wrist and elbow excursions inside the phrase. Start with the
        # same settled contact transition as the shared one-frame controller.
        fine=gaussian_filter1d(target[:,16:20],.4,axis=0,mode='nearest')
        phase=np.clip((times-.4)/.4,0,1)
        blend=(phase**3*(10-15*phase+6*phase**2))[:,None,None]
        if arm_start_sigma is not None:
            smooth[:,16:20]=gaussian_filter1d(target[:,16:20],arm_start_sigma,axis=0,mode='nearest')
        smooth[:,16:20]+=blend*(fine-smooth[:,16:20])
    history={}
    if rehearsal:
        previous=output_bank/parent_mode/src.parent.name/row['build']
        incremental,error=rehearsal_offset(previous,src,model_path,m,times,target)
        total=incremental
        if rehearsal>1:
            with np.load(previous/'plan.npz') as prior:
                total=total+prior['rehearsal_offset_m']
        smooth+=total
        history=dict(rehearsal_offset_m=total,prior_error_m=error,prior_trial=str(previous.relative_to(HERE)))
    keys=plan_whole_body(m,installed,smooth) if use_legs else plan_upper(m,installed,smooth,bounded,pitch)
    if hand_clearance:
        from dart_hand_clearance import plan as clear_hands
        keys=clear_hands(m,keys)
    solution=plan_forces(m,keys,times,None,ctrl,minimize_shear=contact_method=='min-shear')
    if contact_method=='native-pressure':
        from dart_pressure_forces import plan
        solution=plan(m,keys,solution)
    np.savez_compressed(out/'plan.npz',qpos=keys,initial_ctrl=ctrl,**history,**solution)
    failed=np.flatnonzero(solution['solver_status'])
    if len(failed):
        return dict(source=row['source'],build=row['build'],rejection='Contact forces could not be planned',
                    plan=str((out/'plan.npz').relative_to(HERE)),failed_source_frames=failed.tolist())
    run(model_path,src,out,True,False,False,False,False,True,motion_contacts=True,
        moving_start=(installed,ctrl,shift,.5),prepared_qpos=keys,planned_torques=solution['torque_nm'],head_calibration=ray)
    result=audit(src,model_path,out)
    result['kinematic_peak_cm']=json.loads((out/'report.json').read_text())['fit']['peak_cm']
    result['unsupported_root_ticks']=int(np.sum(np.linalg.norm(solution['unsupported_root'],axis=1)>.01))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    parser.add_argument('--bounded',action='store_true')
    parser.add_argument('--use-legs',action='store_true',help='Fit the mobile pelvis and legs with both shoes held at their loaded poses')
    parser.add_argument('--sigma',type=float,default=1.5,help='Target smoothing width in source frames')
    parser.add_argument('--pelvis-pitch',action='store_true',help='Fit sagittal pelvis tilt with unchanged loaded leg chains')
    parser.add_argument('--arm-detail',action='store_true',help='Use finer elbow and wrist targets after the loaded starting transition')
    parser.add_argument('--arm-start-sigma',type=float,help='Arm-target smoothing width at the start, in source frames')
    parser.add_argument('--hand-clearance',action='store_true',help='Fit free wrist rotations to avoid hand-body collision')
    parser.add_argument('--contact-method',choices=['min-shear','native-pressure'])
    parser.add_argument('--rehearsal',type=int,default=0,help='Iteration of source-preserving physical replay correction, using the preceding saved trial')
    args=parser.parse_args()
    if args.arm_start_sigma is not None and (not args.arm_detail or not np.isfinite(args.arm_start_sigma) or args.arm_start_sigma<=0):
        parser.error('Initial arm smoothing requires arm detail and a positive finite width')
    if args.rehearsal<0:
        parser.error('Expected a nonnegative rehearsal number')
    if args.arm_detail and args.sigma<=0:
        parser.error('The shared body target needs positive smoothing')
    if args.pelvis_pitch and (not args.bounded or args.use_legs):
        parser.error('Pelvis pitch requires bounded double support')
    if args.sigma<0 or not np.isfinite(args.sigma):
        parser.error('Expected a finite nonnegative smoothing width')
    bank=args.bank.resolve()
    mode=mode_name(args.bounded,args.use_legs,args.sigma,args.pelvis_pitch,args.arm_detail,args.arm_start_sigma,args.contact_method,args.hand_clearance)
    if args.rehearsal:
        mode+=f'-rehearsal{args.rehearsal}'
    inputs=json.loads((bank/'physics.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(partial(trial,bounded=args.bounded or args.use_legs,use_legs=args.use_legs,sigma=args.sigma,pitch=args.pelvis_pitch,arm_detail=args.arm_detail,rehearsal=args.rehearsal,arm_start_sigma=args.arm_start_sigma,contact_method=args.contact_method,hand_clearance=args.hand_clearance),inputs))
    (bank/(mode+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
