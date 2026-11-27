"""Use an admitted balance as the contact schedule while tracking a newly decoded phrase."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from contact_inverse import MissingTerminalEquilibrium, plan_forces, terminal_equilibrium
from equilibrium_stance import static_fit
from dart_double_support import enforce_ranges
from dart_pressure_forces import plan as native_pressure
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import ROOT, audit
from world_reference import BODIES, calibrated_head, reference


def read(path):
    return json.loads(path.read_text())


def register_seed(m, poses, target):
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    d.qpos[:]=poses[0]
    mj.mj_kinematics(m,d)
    axis=d.xpos[ids[2]]-d.xpos[ids[1]]
    yaw=Rotation.from_rotvec([0,0,-np.arctan2(axis[1],axis[0])])
    poses[:,:3]=yaw.apply(poses[:,:3])
    poses[:,3:7]=(yaw*Rotation.from_quat(poses[:,3:7],scalar_first=True)).as_quat(scalar_first=True)
    toe=(target[0,[10,11]]-yaw.apply(d.xpos[ids][[10,11]])).mean(0)
    poses[:,:2]+=toe[:2]
    return -toe[2],yaw,toe[:2]


def track(m,seeds,target,times,ids,installed=None,support_fit=False):
    """Fit new landmark targets, preserving the guide's foot transforms and horizontal mass center."""
    d=mj.MjData(m)
    feet=[ids[7],ids[8]]
    jp=np.empty((len(ids),3,m.nv))
    jr=np.empty((2,3,m.nv))
    jc=np.empty((3,m.nv))
    pelvis_jac=np.empty((3,m.nv))
    toe_joints=[m.joint('joint_'+side+'_mtp') for side in ('left','right')]
    dofs=np.setdiff1d(np.arange(m.nv),[j.dofadr[0] for j in toe_joints])
    joints=[m.joint(j) for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_dofadr[j] in dofs]
    poses=seeds.copy()
    foot_delta=np.zeros((2,3))
    com_delta=np.zeros(2)
    if installed is not None:
        d.qpos[:]=seeds[0]
        mj.mj_fwdPosition(m,d)
        foot_delta-=d.xpos[feet]
        com_delta-=d.subtree_com[ids[0],:2]
        d.qpos[:]=installed
        mj.mj_fwdPosition(m,d)
        foot_delta+=d.xpos[feet]
        com_delta+=d.subtree_com[ids[0],:2]
    for i,seed in enumerate(seeds):
        d.qpos[:]=seed
        mj.mj_fwdPosition(m,d)
        foot=d.xpos[feet]+foot_delta
        angle=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
        pelvis=Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3))
        mass=d.subtree_com[ids[0],:2]+com_delta
        ease=min(1.,times[i]/.4)
        if installed is not None or support_fit:
            ease=1.
        goal=d.xpos[ids]+ease**2*(3-2*ease)*(target[i]-d.xpos[ids])
        for _ in range(12):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            for j,body in enumerate(ids):
                mj.mj_jacBody(m,d,jp[j],jr[j-7] if j in (7,8) else None,body)
            mj.mj_jacSubtreeCom(m,d,jc,ids[0])
            rotation=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
            mat=np.vstack((jp.reshape(-1,m.nv),50*jp[[7,8]].reshape(6,m.nv),12*jr.reshape(6,m.nv),40*jc[:2]))[:,dofs]
            rhs=np.r_[(goal-d.xpos[ids]).ravel(),50*(foot-d.xpos[feet]).ravel(),
                      12*(angle*rotation.inv()).as_rotvec().ravel(),40*(mass-d.subtree_com[ids[0],:2])]
            if support_fit:
                # The left shoe supports the dancer. Give the raised shoe freedom
                # to follow the source while preserving the guide's pelvis and support center.
                ankle_weight=np.array([50.,50. if foot[1,2]-foot[0,2]<.02 else 1.])
                rotation_weight=np.array([12.,12. if ankle_weight[1]>1. else .4])
                residual=goal-d.xpos[ids]
                weight=np.clip(np.linalg.norm(residual,axis=1)/.005,1.,4.)
                mj.mj_jacBody(m,d,None,pelvis_jac,ids[0])
                attitude=Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3))
                mat=np.vstack(((weight[:,None,None]*jp).reshape(-1,m.nv),
                               (ankle_weight[:,None,None]*jp[[7,8]]).reshape(6,m.nv),
                               (rotation_weight[:,None,None]*jr).reshape(6,m.nv),40*jc[:2],pelvis_jac))[:,dofs]
                rhs=np.r_[(weight[:,None]*residual).ravel(),(ankle_weight[:,None]*(foot-d.xpos[feet])).ravel(),
                          (rotation_weight[:,None]*(angle*rotation.inv()).as_rotvec()).ravel(),
                          40*(mass-d.subtree_com[ids[0],:2]),(pelvis*attitude.inv()).as_rotvec()]
            dq=np.zeros(m.nv)
            dq[dofs]=np.linalg.solve(mat.T@mat+.009*np.eye(len(dofs)),mat.T@rhs)
            mj.mj_integratePos(m,d.qpos,dq,min(1.,.035/max(abs(dq).max(),1e-10)))
            enforce_ranges(m,d.qpos,joints)
            if abs(dq).max()<1e-5:
                break
        poses[i]=d.qpos
    return poses


def trial(job):
    bank,original,parent,fit,mode,rig_reference=job
    settled=mode=='settled-pressure'
    fit_start=mode=='fitted-start'
    support_fit=mode=='support-fit'
    src=HERE/original['source']
    assert src.parent.name=='left-stance' and parent['prepared_pass']
    guide=HERE/parent['trial']
    rig=Path(read(guide/'report.json')['rig'])
    m=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    assert original['rig_sha256']==parent['physics_sha256']==digest(rig/'actuated_model.xml')
    assert digest(guide/'plan.npz')==parent['plan_sha256']
    with np.load(src/'motion.npz') as raw:
        time,target=reference(m,raw['positions_y_up'],read(src/'generation.json')['fps'])
    neutral=read(HERE/'omni-alignment/neutral-head.json')['neutral_ray']
    target[:,13]=calibrated_head(m,target,neutral)
    with np.load(rig_reference) as clock:
        guide_time=clock['guide_time_s']
    with np.load(guide/'plan.npz') as archive:
        idx=np.searchsorted(archive['time_s'],guide_time-1e-8)
        np.testing.assert_allclose(archive['time_s'][idx],guide_time,atol=1e-8)
        flat=archive['qpos'][0].copy()
        seed=archive['qpos'][idx]
        pressure=archive['desired_pressure_xy'][idx]
    shift,yaw,offset=register_seed(m,seed,target)
    pressure=yaw.apply(np.c_[pressure,np.zeros(len(pressure))])[:,:2]+offset
    target[:,:,2]+=shift
    ids=[m.body('body_'+b).id for b in BODIES]
    installation=None
    if fit_start:
        flat[:3]=yaw.apply(flat[:3])+[*offset,0.]
        flat[3:7]=(yaw*Rotation.from_quat(flat[3:7],scalar_first=True)).as_quat(scalar_first=True)
        initial,ctrl,installation=static_fit(m,seed[0],target[0],True,flat)
        extra=installation['source_height_adjustment_m']
        target[:,:,2]+=extra
        shift+=extra
        if installation['max_motor_capacity_fraction']>1:
            raise ValueError('Loaded start exceeds motor capacity')
    elif support_fit:
        initial=seed[0]
    else:
        initial,ctrl=terminal_equilibrium(m,seed[0])
        seed[0]=initial
    poses=track(m,seed,target,time,ids,initial if fit_start else None,support_fit) if fit else seed.copy()
    if support_fit:
        initial,ctrl=terminal_equilibrium(m,poses[0])
    poses[0]=initial
    result=dict(source=original['source'],build=original['build'],fit_generated=fit,installation=installation,phase_guide=parent['trial'],
                phase_guide_plan_sha256=parent['plan_sha256'],source_sha256=original['source_sha256'],rig_sha256=original['rig_sha256'])
    try:
        terminal,last=terminal_equilibrium(m,poses[-1])
    except MissingTerminalEquilibrium as exc:
        result['rejection']=str(exc)
        return result
    if settled or fit_start or support_fit:
        # Join the entire moving plan to both loaded equilibria with zero endpoint velocity.
        # Preserve the original generated targets for native scoring throughout both joins.
        delta=np.empty(m.nv)
        for i,t in enumerate(time):
            edge=min(t,time[-1]-t)
            if edge>=.5:
                continue
            base=initial if t<.5 else terminal
            u=edge/.5
            mj.mj_differentiatePos(m,delta,1.,base,poses[i])
            poses[i]=base
            mj.mj_integratePos(m,poses[i],delta,u**3*(10-15*u+6*u*u))
    forces=plan_forces(m,poses,time,'left',ctrl,pressure)
    if settled:
        forces=native_pressure(m,poses,forces)
    blend=np.clip((time-time[-1]+.6)/.3,0,1)
    blend=blend**3*(10-15*blend+6*blend*blend)
    torque=forces['torque_nm']
    forces['torque_nm']=(1-blend[:,None])*torque+blend[:,None]*last
    trial_name='contact-guide-source' if fit else 'contact-guide-control'
    if mode!='comparison':
        trial_name+='-'+mode
    out=bank/'physics'/original['build']/src.name/trial_name
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'plan.npz',time_s=time,qpos=poses,guide_time_s=guide_time,guide_qpos=seed,
                        desired_pressure_xy=pressure,initial_ctrl=ctrl,**forces)
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,head_calibration=neutral,
        moving_start=(initial,ctrl,shift,.4),prepared_qpos=poses,planned_torques=forces['torque_nm'])
    check=dict(rig_sha256=original['rig_sha256'],source_sha256=digest(src/'motion.npz'),plan_sha256=digest(out/'plan.npz'))
    (out/'check.json').write_text(json.dumps(check,indent=2)+'\n')
    result['native']=audit(out)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    variants=p.add_mutually_exclusive_group()
    variants.add_argument('--settled-pressure',action='store_const',const='settled-pressure',dest='mode',
                          help='Ease toward moving targets and distribute pressure at native shoe contacts')
    variants.add_argument('--fit-start',action='store_const',const='fitted-start',dest='mode',
                          help='Fit the loaded starting stance to the source and anchor the guide to its shoes')
    variants.add_argument('--support-fit',action='store_const',const='support-fit',dest='mode',
                          help='Anchor the loaded shoe and pelvis while fitting the largest source errors')
    p.set_defaults(mode='comparison')
    args=p.parse_args()
    bank=args.bank.resolve()
    request=read(bank/'request.json')
    guides=HERE/'dip-feedback-guides'
    rig_reference,=[p for p in guides.rglob('left-rig.npz') if digest(p)==request['rig_reference_sha256']]
    old=read(bank/'physics/verification.json')
    parents={r['build']:r for r in read(ROOT/'verified-terminal-effort.json')}
    fits=(True,) if args.mode in ('fitted-start','support-fit') else (False,True)
    jobs=[(bank,row,parents[row['build']],fit,args.mode,rig_reference) for row in old for fit in fits]
    rows=[]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(len(jobs),6)) as pool:
            rows=list(pool.map(trial,jobs))
    report=bank/'physics'/f'contact-guide-{args.mode}.json'
    report.write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['fit_generated'],r.get('native',{}).get('max_source_error_cm'),r.get('rejection')) for r in rows])
