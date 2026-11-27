"""Compute bounded feedforward torques using the fitted path and the shoe contact wrench."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import linprog,least_squares
from scipy.spatial.transform import Rotation
from scipy.linalg import solve_banded
from scipy.spatial import ConvexHull

from equilibrium_stance import ROOT
from omni_alignment import HERE,run
from omni_support_wrench import sole_vertices, wrench, cop
from pose_admission import first_pose_violation
from support_transfer import score
from world_reference import BODIES


class MissingTerminalEquilibrium(ValueError):
    """The installed rig could not settle into the planned final support pose."""


def smooth_path(m,plan,sigma,settle_end):
    # Average local pose differences on the quaternion manifold, then restore
    # both shoe trajectories. Keep the source clock and the installed first pose.
    source=plan['qpos']
    time=plan['time_s']
    dt=time[1]-time[0]
    result=source.copy()
    radius=int(np.ceil(3*sigma))
    offsets=np.arange(-radius,radius+1)
    weights=np.exp(-.5*(offsets/sigma)**2)
    weights/=weights.sum()
    d=mj.MjData(m)
    d.qpos[:]=source[0]
    mj.mj_kinematics(m,d)
    ankles=[m.body(f'body_{s}_ankle').id for s in ('left','right')]
    home_rot=Rotation.from_matrix(d.xmat[ankles].reshape(2,3,3))
    toe=[m.joint(f'joint_{s}_mtp').qposadr[0] for s in ('left','right')]
    jac=np.empty((2,2,3,m.nv))
    dq=np.empty(m.nv)
    for i in range(1,len(source)):
        window=np.clip(i+offsets,0,len(source)-1)
        shift=np.zeros(m.nv)
        for j,w in zip(window,weights):
            mj.mj_differentiatePos(m,dq,1.,source[i],source[j])
            shift+=w*dq
        pose=result[i]
        mj.mj_integratePos(m,pose,shift,1.)
        foot=np.average(plan['ankle_world_m'][window],axis=0,weights=weights)
        desired_rotation=home_rot
        if 'swing_rotation_delta' in plan:
            swing=int(plan['swing_index'])
            rotation=np.average(plan['swing_rotation_delta'][window],axis=0,weights=weights)
            desired_rotation=Rotation.from_quat(home_rot.as_quat())
            desired_rotation[swing]=Rotation.from_rotvec(rotation)*home_rot[swing]
        elif 'swing_roll_rad' in plan:
            swing=int(plan['swing_index'])
            roll=np.average(plan['swing_roll_rad'][window],weights=weights)
            desired_rotation=Rotation.from_quat(home_rot.as_quat())
            desired_rotation[swing]=Rotation.from_rotvec(roll*plan['swing_roll_axis'])*home_rot[swing]
        if time[i]<.45:
            u=time[i]/.45
            ease=u**3*(10-15*u+6*u*u)
            mj.mj_differentiatePos(m,dq,1.,source[0],pose)
            pose[:]=source[0]
            mj.mj_integratePos(m,pose,dq,ease)
            foot=plan['ankle_world_m'][0]+ease*(foot-plan['ankle_world_m'][0])
        if settle_end and time[-1]-time[i]<.6:
            u=(time[-1]-time[i])/.6
            ease=u**3*(10-15*u+6*u*u)
            mj.mj_differentiatePos(m,dq,1.,source[-1],pose)
            pose[:]=source[-1]
            mj.mj_integratePos(m,pose,dq,ease)
            foot=plan['ankle_world_m'][-1]+ease*(foot-plan['ankle_world_m'][-1])
        d.qpos[:]=pose
        d.qpos[toe]=source[0,toe]
        for _ in range(6):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            rot=Rotation.from_matrix(d.xmat[ankles].reshape(2,3,3))
            err=np.r_[(foot-d.xpos[ankles]).ravel(),(desired_rotation*rot.inv()).as_rotvec().ravel()]
            if abs(err).max()<2e-6:
                break
            for j,b in enumerate(ankles):
                mj.mj_jacBody(m,d,jac[0,j],jac[1,j],b)
            mat=jac.reshape(12,m.nv)
            mj.mj_integratePos(m,d.qpos,mat.T@np.linalg.solve(mat@mat.T+.00001*np.eye(12),err),1.)
        pose[:]=d.qpos
    return result


def correct_pressure(m,plan):
    """Adjust whole-body mass position while keeping both prepared feet in place."""
    q=plan['qpos']
    time=plan['time_s']
    dt=time[1]-time[0]
    d=mj.MjData(m)
    pelvis=m.body('body_pelvis').id
    feet=[m.body(f'body_{s}_ankle').id for s in ('left','right')]
    active=list(range(6))
    for side in ('left','right'):
        for part in ('hip','knee','ankle','roll_ankle'):
            joint=m.joint(f'joint_{side}_{part}')
            active.extend(range(joint.dofadr[0],joint.dofadr[0]+(3 if part=='hip' else 1)))
    active=np.array(active)
    jac=np.empty((2,2,3,m.nv))
    jc=np.empty((3,m.nv))
    delta=np.zeros(m.nv)
    hist=[]
    for iteration in range(5):
        v=np.zeros((len(q),m.nv))
        for i in range(len(q)-1):
            mj.mj_differentiatePos(m,v[i],dt,q[i],q[i+1])
        v[1:-1]=.5*(v[1:-1]+v[:-2])
        v[0]=0.
        acc=np.gradient(v,dt,axis=0)
        pressure=[]
        com=[]
        for i in range(len(q)):
            d.qpos[:]=q[i]
            d.qvel[:]=v[i]
            f,moment=wrench(m,d,acc[i])
            pressure.append(cop(f,moment))
            com.append(d.subtree_com[pelvis].copy())
        com=np.array(com)
        residual=plan['desired_pressure_xy']-pressure
        hist.append(np.asarray(pressure))
        if iteration==4:
            break
        # The second central derivative used above is a two-tick stencil in
        # the interior. Solve for each parity of ticks with anchored endpoints.
        shift=np.zeros((len(time),2))
        for parity in (0,1):
            sel=np.arange(parity,len(time),2)[1:-1]
            coeff=com[sel,2]/(9.81*(2*dt)**2)
            band=np.zeros((3,len(sel)))
            band[1]=1+2*coeff
            band[0,1:]=-coeff[:-1]
            band[2,:-1]=-coeff[1:]
            shift[sel]=solve_banded((1,1),band,residual[sel])
        # Use a continuous correction across even and odd source frames.
        shift[1:-1]=.25*shift[:-2]+.5*shift[1:-1]+.25*shift[2:]
        for i in range(1,len(q)):
            d.qpos[:]=q[i]
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            home=d.xpos[feet].copy()
            rotation=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
            goal=com[i,:2]+.65*shift[i]
            for _ in range(7):
                mj.mj_kinematics(m,d)
                mj.mj_comPos(m,d)
                orient=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
                err=np.r_[(home-d.xpos[feet]).ravel(),(rotation*orient.inv()).as_rotvec().ravel(),
                          goal-d.subtree_com[pelvis,:2]]
                if abs(err).max()<1e-6:
                    break
                for k,b in enumerate(feet):
                    mj.mj_jacBody(m,d,jac[0,k],jac[1,k],b)
                mj.mj_jacSubtreeCom(m,d,jc,pelvis)
                full=np.vstack([jac.reshape(12,m.nv),jc[:2]])[:,active]
                delta[active]=full.T@np.linalg.solve(full@full.T+.0001*np.eye(14),err)
                mj.mj_integratePos(m,d.qpos,delta,1.)
            q[i]=d.qpos
    plan['estimated_pressure_xy_by_iteration']=np.array(hist)
    plan['fitted_com_xy']=com[:,:2]


def separate(m,q):
    """Resolve residual hand/thigh contact using arm joints while keeping both legs fixed."""
    d=mj.MjData(m)
    arm_dofs=[]
    for j in range(m.njnt):
        if any(s in m.joint(j).name for s in ('shoulder','elbow','wrist')):
            start=m.jnt_dofadr[j]
            arm_dofs.extend(range(start,start+(3 if m.jnt_type[j]==mj.mjtJoint.mjJNT_BALL else 1)))
    for pose in q:
        d.qpos[:]=pose
        for _ in range(25):
            mj.mj_fwdPosition(m,d)
            matrix=[]
            desired=[]
            for c in d.contact:
                if m.geom('floor').id in c.geom or c.dist>=-.0002:
                    continue
                jacs=np.empty((2,3,m.nv))
                for i,g in enumerate(c.geom):
                    mj.mj_jac(m,d,jacs[i],None,c.pos,m.geom_bodyid[g])
                row=(c.frame[:3]@(jacs[1]-jacs[0]))[arm_dofs]
                if np.linalg.norm(row)>1e-6:
                    matrix.append(row)
                    desired.append(.0008-c.dist)
            if not matrix:
                break
            jac=np.array(matrix)
            delta=np.zeros(m.nv)
            delta[arm_dofs]=np.linalg.lstsq(np.vstack([jac,.003*np.eye(len(arm_dofs))]),
                                           np.r_[desired,np.zeros(len(arm_dofs))],rcond=None)[0]
            mj.mj_integratePos(m,d.qpos,delta,min(1,.04/max(1e-8,abs(delta).max())))
        pose[:]=d.qpos


def plan_forces(m,q,time,side,initial_ctrl,pressure=None,*,minimize_shear=False):
    d=mj.MjData(m)
    weight=m.body_mass.sum()*9.81
    meshes=[sole_vertices(m,s) for s in ('left','right')]
    dt=time[1]-time[0]
    vel=np.zeros((len(q),m.nv))
    for i in range(len(q)-1):
        mj.mj_differentiatePos(m,vel[i],dt,q[i],q[i+1])
    center_v=vel.copy()
    center_v[0]=0
    center_v[1:-1]=(vel[:-2]+vel[1:-1])*.5
    ac=np.gradient(center_v,dt,axis=0)
    cap=m.actuator_forcerange[:,1]
    if pressure is not None:
        d.qpos[:]=q[0]
        d.ctrl[:]=initial_ctrl
        mj.mj_forward(m,d)
        free_side='right' if side=='left' else 'left'
        initial_free=0.
        for number,c in enumerate(d.contact):
            if m.geom('floor').id in c.geom and any(m.geom(int(g)).name.startswith('sole_'+free_side) for g in c.geom):
                f=np.zeros(6)
                mj.mj_contactForce(m,d,number,f)
                initial_free+=f[0]/weight
        displacement=np.linalg.norm(pressure-pressure[0],axis=1)
        free_share=initial_free*(1-displacement/displacement.max())
    torque=[]
    forces=[]
    residual=[]
    statuses=[]
    # Relaxed comparison uses a 1 mm contact band measured above the physical
    # floor. Only points on those low mesh sections may supply a ground force.
    for i,pose in enumerate(q):
        d.qpos[:]=pose
        d.qvel[:]=center_v[i]
        mj.mj_forward(m,d)
        d.qacc[:]=ac[i]
        required=np.zeros(m.nv)
        mj.mj_rne(m,d,1,required)
        required-=d.qfrc_passive
        moment=np.zeros((m.nu,m.nv))
        mj.mju_sparse2dense(moment,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        columns=[]
        foot_ids=[]
        ray_cost=[]
        for foot,parts in enumerate(meshes):
            by_body={}
            for g,verts in parts.items():
                world=verts@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                low=world[world[:,2]<=.001]
                if len(low):
                    by_body.setdefault(m.geom_bodyid[g],[]).extend(low[:,:2])
            for body,points in by_body.items():
                xy=np.unique(np.round(points,6),axis=0)
                if len(xy)>2 and np.linalg.matrix_rank(xy-xy[0])==2:
                    xy=xy[ConvexHull(xy).vertices]
                for point in xy:
                    jac=np.empty((3,m.nv))
                    mj.mj_jac(m,d,jac,None,np.r_[point,0.],body)
                    # Four friction-pyramid edges per point. mu .7 is below the
                    # rig's compiled .8 tangential friction coefficient.
                    basis=np.array([[.7,0,1],[-.7,0,1],[0,.7,1],[0,-.7,1]])
                    if minimize_shear:
                        # Also permit pure compression. Charging the tangential
                        # rays discourages redundant opposing friction forces.
                        basis=np.vstack([basis,[0,0,1]])
                        ray_cost.extend([1e-5]*4+[0.])
                    columns.extend(weight*basis@jac)
                    foot_ids.extend([foot]*len(basis))
        # Seek the smallest unprovided root wrench, keeping all motor torques
        # within bounds. Penalize motor changes secondarily to reduce chatter.
        rays=len(columns)
        matrix=np.column_stack([moment.T*cap,np.array(columns).reshape(-1,m.nv).T])
        slack=np.eye(m.nv)[:,:6]*weight
        variables=m.nu+rays+12+m.nu
        eq=np.column_stack([matrix,slack,-slack,np.zeros((m.nv,m.nu))])
        prior=torque[-1]/cap if torque else initial_ctrl/cap
        a=np.zeros((2*m.nu,variables))
        a[:m.nu,:m.nu]=np.eye(m.nu)
        a[m.nu:,:m.nu]=-np.eye(m.nu)
        a[:m.nu,-m.nu:]=-np.eye(m.nu)
        a[m.nu:,-m.nu:]=-np.eye(m.nu)
        cost=np.r_[np.zeros(m.nu),np.full(rays,1e-7),np.ones(12),np.full(m.nu,1e-6)]
        if minimize_shear:
            cost[m.nu:m.nu+rays]+=ray_cost
        if pressure is not None:
            free=np.asarray(foot_ids,dtype=int)==int(side=='left')
            normal_row=np.r_[np.zeros(m.nu),free,np.zeros(12+m.nu)]
            eq=np.vstack([eq,normal_row])
            eq=np.column_stack([eq,np.r_[np.zeros(m.nv),1],np.r_[np.zeros(m.nv),-1]])
            a=np.pad(a,((0,0),(0,2)))
            b_eq=np.r_[required,free_share[i]*required[2]/weight]
            cost=np.r_[cost,.0003,.0003]
        else:
            b_eq=required
        solution=linprog(cost,A_ub=a,b_ub=np.r_[prior,-prior],A_eq=eq,b_eq=b_eq,
                         bounds=[(-1,1)]*m.nu+[(0,None)]*(len(cost)-m.nu),method='highs')
        statuses.append(solution.status)
        if solution.success:
            x=solution.x
            torque.append(x[:m.nu]*cap)
            f=x[m.nu:m.nu+rays]
            forces.append([weight*f[np.array(foot_ids,dtype=int)==s].sum() for s in (0,1)])
            residual.append((required-matrix@x[:m.nu+rays])[:6])
        else:
            torque.append(initial_ctrl if not torque else torque[-1])
            forces.append([np.nan,np.nan])
            residual.append(np.full(6,np.nan))
    return dict(torque_nm=np.array(torque),normal_N=np.array(forces),unsupported_root=np.array(residual),
                solver_status=np.array(statuses),velocity=center_v,acceleration=ac)


def terminal_equilibrium(m,pose):
    d=mj.MjData(m)
    attitude=Rotation.from_quat(pose[3:7],scalar_first=True)
    weight=m.body_mass.sum()*9.81
    def residual(x):
        d.qpos[:]=pose
        d.qpos[2]+=x[0]
        d.qpos[3:7]=(Rotation.from_rotvec([*x[1:],0])*attitude).as_quat(scalar_first=True)
        d.qacc[:]=0.
        mj.mj_inverse(m,d)
        world=d.xmat[m.body('body_pelvis').id].reshape(3,3)@d.qfrc_inverse[3:6]
        return np.r_[d.qfrc_inverse[2],4*world[:2]]/weight
    fit=least_squares(residual,np.zeros(3),bounds=(-.03,.03),gtol=1e-12,xtol=1e-12,ftol=1e-12)
    if np.linalg.norm(residual(fit.x))>1e-5:
        raise MissingTerminalEquilibrium('Could not find a terminal double-support equilibrium')
    required=d.qfrc_inverse.copy()
    mj.mj_forward(m,d)
    moment=np.zeros((m.nu,m.nv))
    mj.mju_sparse2dense(moment,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
    ctrl=np.linalg.lstsq(moment.T,required,rcond=None)[0]
    if np.any(np.abs(ctrl)>m.actuator_forcerange[:,1]):
        raise ValueError('Terminal equilibrium exceeds actuator limits')
    return d.qpos.copy(),ctrl


def replay(folder,execute,load_share,sigma,correct,settle_end,return_to_stance,end_equilibrium,terminal_effort=False):
    old=json.loads((folder/'report.json').read_text())
    rig,src=Path(old['rig']),Path(old['source'])
    side=src.parent.name.split('-')[0]
    xml=rig/'actuated_model.xml'
    m=mj.MjModel.from_xml_path(str(xml))
    out=folder.parent/('inverse-transfer' if folder.name=='clearance-transfer' and not load_share else 'inverse-'+folder.name+('-share' if load_share else ''))
    if sigma:
        out=out.with_name(out.name+f"-smooth{sigma:g}")
    if correct:
        out=out.with_name(out.name+"-corrected")
    if settle_end:
        out=out.with_name(out.name+"-settle")
    if return_to_stance:
        out=out.with_name(out.name+"-return")
    if end_equilibrium:
        out=out.with_name(out.name+"-end-load")
    if terminal_effort:
        out=out.with_name(out.name+"-terminal-effort")
    out.mkdir(exist_ok=True)
    with np.load(folder/'plan.npz') as saved:
        plan={k:saved[k] for k in saved}
    with np.load(folder.parent/'loaded-equilibrium/static-fit.npz') as z:
        start=(z['qpos'],z['motor_commands'],old['installation_vertical_shift_m'],.5)
    if sigma:
        plan['qpos']=smooth_path(m,plan,sigma,settle_end)
    poses=plan['qpos']
    separate(m,poses)
    if correct:
        correct_pressure(m,plan)
        separate(m,poses)
    terminal_pose, terminal_ctrl = start[:2]
    if end_equilibrium or terminal_effort:
        terminal_pose,terminal_ctrl = terminal_equilibrium(m,poses[-1])
    if return_to_stance or end_equilibrium:
        # The prompt ends with the free shoe back on the floor. Return to
        # the measured double-support equilibrium and hold it through the end.
        end=plan['time_s'][-1]
        u=np.clip((end-.4-plan['time_s'])/1.,0.,1.)
        keep=u**3*(10-15*u+6*u*u)
        dq=np.empty(m.nv)
        for i in np.flatnonzero(keep<1.):
            mj.mj_differentiatePos(m,dq,1.,terminal_pose,poses[i])
            poses[i]=terminal_pose
            mj.mj_integratePos(m,poses[i],dq,keep[i])
    np.testing.assert_allclose(poses[0],start[0],rtol=0,atol=1e-12)
    audit=first_pose_violation(m,mj.MjData(m),poses,plan['time_s'])
    solution=plan_forces(m,poses,plan['time_s'],side,start[1],plan['desired_pressure_xy'] if load_share else None)
    if return_to_stance or end_equilibrium or terminal_effort:
        end=plan['time_s'][-1]
        idle=np.clip((plan['time_s']-(end-.6))/.3,0.,1.)
        idle=idle**3*(10-15*idle+6*idle*idle)
        solution['lp_torque_nm']=solution['torque_nm'].copy()
        solution['torque_nm']=(1-idle[:,None])*solution['torque_nm']+idle[:,None]*terminal_ctrl
        solution['idle_blend']=idle
        solution['terminal_ctrl']=terminal_ctrl
    plan['initial_ctrl']=start[1]
    np.savez_compressed(out/'plan.npz',**plan,**solution)
    residual=solution['unsupported_root']
    ok=(np.linalg.norm(residual[:,:3],axis=1)<.01)&(np.linalg.norm(residual[:,3:],axis=1)<.01)
    checks=dict(build=folder.parents[1].name,source_sha256=sha256((src/'motion.npz').read_bytes()).hexdigest(),
                rig_sha256=sha256(xml.read_bytes()).hexdigest(),input_plan_sha256=sha256((folder/'plan.npz').read_bytes()).hexdigest(),
                plan_sha256=sha256((out/'plan.npz').read_bytes()).hexdigest(),kinematic_violation=audit,
                source_ticks=len(poses),wrench_feasible_ticks=int(ok.sum()),
                infeasible_times_s=plan['time_s'][~ok].tolist(),failed_solver_ticks=int(np.sum(solution['solver_status']!=0)))
    if execute:
        neutral=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
        run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,head_calibration=neutral,
            moving_start=start,prepared_qpos=poses,planned_torques=solution['torque_nm'])
        checks['replay']=score(out,src,xml,plan,plan['time_s'],side)
    (out/'check.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks['build'],checks['wrench_feasible_ticks'],audit,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',default='clearance-transfer')
    parser.add_argument('--load-share',action='store_true')
    parser.add_argument('--smooth',type=float,default=0.,help='Gaussian width in source ticks for the prepared joint path')
    parser.add_argument('--correct-pressure',action='store_true')
    parser.add_argument('--settle-end',action='store_true',help='Ease the prepared joint and shoe paths into their final pose')
    parser.add_argument('--return-to-stance',action='store_true')
    parser.add_argument('--end-equilibrium',action='store_true')
    parser.add_argument('--terminal-effort',action='store_true',help='Blend the endpoint motor efforts to an equilibrium estimate while preserving the joint path')
    args=parser.parse_args()
    if args.end_equilibrium and args.return_to_stance:
        parser.error('Select one terminal stance')
    if args.settle_end and not args.smooth:
        parser.error('--settle-end requires a smoothed path')
    if not 0<=args.smooth<=5:
        parser.error('Choose a width between 0 and 5 source ticks')
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(partial(replay,execute=args.execute,load_share=args.load_share,sigma=args.smooth,correct=args.correct_pressure,settle_end=args.settle_end,return_to_stance=args.return_to_stance,end_equilibrium=args.end_equilibrium,terminal_effort=args.terminal_effort),sorted(ROOT.glob(f'mri-*/*/{args.plan}'))))
