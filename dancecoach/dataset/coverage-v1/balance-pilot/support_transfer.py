"""Prepare and physically test a balance with an explicit transfer onto the loaded shoe."""
import argparse
from functools import partial
from scipy.optimize import lsq_linear
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import savgol_filter
from scipy.linalg import solve_banded
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from equilibrium_stance import ROOT
from omni_alignment import HERE,run
from omni_support_wrench import assess
from omni_timing_check import markers
from pose_admission import first_pose_violation
from world_reference import BODIES,calibrated_head,reference


def ramp(time, start, end):
    u = np.clip((time-start)/(end-start),0,1)
    return u**3*(10-15*u+6*u*u)


class MissingSupportPolygon(ValueError):
    """The installed stance has too few loaded contacts to define an area."""


def source_pressure(model, times, generated, initial, ids, stance_vertices, other_vertices, load, start_com):
    """Project source-implied pressure into support areas over the transfer."""
    from whole_pose_trial import fit
    poses = fit(model, ids, generated, False, False, False, initial_pose=initial)
    data = mj.MjData(model)
    com = np.empty((len(times),3))
    for i,pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model,data)
        mj.mj_comPos(model,data)
        com[i] = data.subtree_com[ids[0]]
    # Smooth the position before estimating the acceleration for the LIP model.
    dt = times[1]-times[0]
    acc = savgol_filter(com,15,3,axis=0,deriv=2,delta=dt)
    raw = com[:,:2] - com[:,2,None]*acc[:,:2]/np.linalg.norm(model.opt.gravity)

    def nearest(vertices):
        hull = ConvexHull(vertices)
        ring = vertices[hull.vertices]
        # Keep a 20 percent margin toward the interior of each support area.
        center = ring.mean(0)
        ring = center + .8*(ring-center)
        edges = np.roll(ring,-1,axis=0)-ring
        delta = raw[:,None,:]-ring
        u = np.clip(np.einsum('tij,ij->ti',delta,edges)/np.sum(edges**2,axis=1),0,1)
        on_edges = ring+u[:,:,None]*edges
        nearest_edge = np.argmin(np.linalg.norm(raw[:,None,:]-on_edges,axis=2),axis=1)
        planes = ConvexHull(ring).equations
        outside = (raw@planes[:,:2].T+planes[:,2]).max(1)>0
        return np.where(outside[:,None],on_edges[np.arange(len(raw)),nearest_edge],raw)

    single = nearest(stance_vertices)
    double = nearest(np.vstack([stance_vertices,other_vertices]))
    desired = (1-load[:,None])*double + load[:,None]*single
    ease = ramp(times,0,.6)
    desired = start_com + ease[:,None]*(desired-start_com)
    return raw, desired, poses


def prepare(m, initial, ctrl, time, generated, raw, side, bounded, clearance, pressure_shaped, absolute_target=False, follow_pressure=False, follow_pelvis=False, swing_roll=False, swing_target=None):
    d = mj.MjData(m)
    ids = [m.body('body_'+s).id for s in BODIES]
    ankles = ids[7:9]
    d.qpos[:] = initial
    d.ctrl[:] = ctrl
    mj.mj_forward(m,d)
    home = d.xpos[ids].copy()
    angles = Rotation.from_matrix(d.xmat[ankles].reshape(2,3,3))
    com0 = d.subtree_com[ids[0],:2].copy()
    # Choose the centroid of the initially loaded contact polygon. Areas
    # compensate for duplicate mesh section vertices and uneven tessellation.
    contacts = []
    other_contacts = []
    floor = m.geom('floor').id
    for i,c in enumerate(d.contact):
        if floor not in c.geom or not any(m.geom(int(g)).name.startswith('sole_') for g in c.geom):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(m,d,i,force)
        if force[0]>1:
            is_stance = any(m.geom(int(g)).name.startswith('sole_'+side) for g in c.geom)
            (contacts if is_stance else other_contacts).append(c.pos[:2].copy())
    xy = np.asarray(contacts).reshape(-1, 2)
    if len(xy) < 3 or np.linalg.matrix_rank(xy[1:] - xy[0], tol=1e-9) < 2:
        raise MissingSupportPolygon(f"{side} shoe has {len(xy)} loaded vertices and no support area at the installed pose")
    hull = xy[ConvexHull(xy).vertices]
    following = np.roll(hull,-1,axis=0)
    cross = hull[:,0]*following[:,1]-following[:,0]*hull[:,1]
    center = (cross[:,None]*(hull+following)).sum(0)/(3*cross.sum())

    free = int(side=='left')
    foot = [7+free,10+free]
    span = max(markers(time,raw[:,foot,1],time[1]-time[0])['spans_s'],key=lambda s:s[1]-s[0])
    # The original 3 cm crossings anchor transfer and landing. Anticipate
    # both so that the supporting foot can carry the load at liftoff.
    load = ramp(time,max(0,span[0]-2.6),span[0]-.65)-ramp(time,span[1]+.65,time[-1])
    lifted = ramp(time,span[0]-.65,span[0])-ramp(time,span[1],span[1]+.65)
    com = com0 + load[:,None]*(center-com0)
    desired_pressure = com.copy()
    pressure_evidence = {}
    if follow_pressure:
        raw_pressure, desired_pressure, source_fit = source_pressure(m,time,generated,initial,ids,xy,
            np.asarray(other_contacts).reshape(-1,2),load,com0)
        com[-1] = desired_pressure[-1]
        pressure_evidence.update(unconstrained_source_pressure_xy=raw_pressure,source_fit_qpos=source_fit)
    if pressure_shaped:
        # Linear inverted pendulum approximation p = c - (h/g)c''. Fit COM
        # to a smooth, prescribed pressure path with the original endpoints.
        h = d.subtree_com[ids[0],2]
        coeff = h/(np.linalg.norm(m.opt.gravity)*(time[1]-time[0])**2)
        band = np.zeros((3,len(time)-2))
        band[1] = 1+2*coeff
        band[0,1:] = -coeff
        band[2,:-1] = -coeff
        rhs = desired_pressure[1:-1].copy()
        rhs[[0,-1]] += coeff*com[[0,-1]]
        com[1:-1] = solve_banded((1,1),band,rhs)
    feet = np.broadcast_to(home[7:9],(len(time),2,3)).copy()
    smooth = savgol_filter(generated,15,3,axis=0)
    if follow_pelvis:
        # The generated hip and lumbar axes specify the orientation of the physical pelvis.
        def pelvis_axes(points):
            lateral=points[...,2,:]-points[...,1,:]
            x=lateral/np.linalg.norm(lateral,axis=-1,keepdims=True)
            forward=np.cross(points[...,3,:]-points[...,0,:],x)
            y=forward/np.linalg.norm(forward,axis=-1,keepdims=True)
            return np.stack([x,y,np.cross(x,y)],axis=-1)
        neutral=mj.MjData(m)
        mj.mj_kinematics(m,neutral)
        rest_axes=pelvis_axes(neutral.xpos[ids])
        orientation=Rotation.from_matrix(pelvis_axes(smooth)@rest_axes.T@neutral.xmat[ids[0]].reshape(3,3))
        pelvis_jac=np.empty((3,m.nv))
    displacement = (smooth[:,foot]-smooth[0,foot]).mean(axis=1)
    # Transfer free-shoe height from measured source displacement using the
    # ratio of rig and source shin lengths, retaining the native source clock.
    ratio = np.linalg.norm(home[4+free]-home[7+free])/np.linalg.norm(raw[0,4+free]-raw[0,7+free])
    rise = (raw[:,foot,1]-raw[0,foot,1]).min(axis=1)*ratio
    displacement[:,2] = np.maximum(0,savgol_filter(rise,15,3))
    if swing_target is not None:
        if swing_target not in ('registered-ankle','registered-shoe') or swing_roll:
            raise ValueError('Choose one swing-shoe target mode')
        displacement=smooth[:,7+free]-home[7+free]
    feet[:,free] += lifted[:,None]*displacement
    attitude_delta=None
    if swing_target=='registered-shoe':
        # An ankle and toe determine the direction of the shoe but leave its twist free.
        start_ray=home[10+free]-home[7+free]
        start_ray/=np.linalg.norm(start_ray)
        rays=smooth[:,10+free]-smooth[:,7+free]
        rays/=np.linalg.norm(rays,axis=1,keepdims=True)
        axes=np.cross(start_ray,rays)
        sine=np.linalg.norm(axes,axis=1)
        cosine=np.clip(rays@start_ray,-1.,1.)
        antipodal=(sine<1e-9)&(cosine<0)
        axes/=np.maximum(sine[:,None],1e-12)
        if antipodal.any():
            transverse=np.cross(start_ray,np.eye(3)[np.abs(start_ray).argmin()])
            axes[antipodal]=transverse/np.linalg.norm(transverse)
        attitude_delta=axes*(lifted*np.arctan2(sine,cosine))[:,None]
        pressure_evidence.update(swing_rotation_delta=attitude_delta,swing_index=free)
    if swing_roll:
        axis=home[10+free]-home[7+free]
        axis[2]=0
        axis/=np.linalg.norm(axis)
        height=feet[:,free,2]-feet[0,free,2]
        fade=np.clip((height-.01)/.03,0,1)
        fade=fade**2*(3-2*fade)
        roll=[0.]
    # Keep the planted leg within reach as the hips shift laterally.
    pelvis_z = np.full(len(time),home[0,2])
    for k in (0,1):
        thigh = np.linalg.norm(home[1+k]-home[4+k])
        shin = np.linalg.norm(home[4+k]-home[7+k])
        hip_xy = home[1+k,:2]+com-com0
        max_z = np.sqrt(np.maximum(0,(.988*(shin+thigh))**2-np.sum((hip_xy-feet[:,k,:2])**2,axis=1)))
        pelvis_z = np.minimum(pelvis_z,feet[:,k,2]+max_z+home[0,2]-home[1+k,2])
    pelvis_z = home[0,2] + load*(pelvis_z-home[0,2])
    if bounded:
        pelvis_z -= .04*load*(np.linalg.norm(home[4]-home[1])+np.linalg.norm(home[7]-home[4]))
    # Use changes in source-relative body shape. The installed stance and the
    # generated world-space pose remain separately available to the evaluator.
    relative = smooth-smooth[:,0:1]
    shape = home-home[0] + relative-relative[0]
    toe_joints = [m.joint('joint_'+s+'_mtp') for s in ('left','right')]
    toe_jac = np.eye(m.nv)[[j.dofadr[0] for j in toe_joints]]
    toe_addresses = [j.qposadr[0] for j in toe_joints]
    hinges = np.flatnonzero((m.jnt_type==mj.mjtJoint.mjJNT_HINGE)&m.jnt_limited)
    balls = np.flatnonzero((m.jnt_type==mj.mjtJoint.mjJNT_BALL)&m.jnt_limited)
    hq = m.jnt_qposadr[hinges]
    limits = m.jnt_range[hinges].copy()
    limits[:,0]+=.003
    limits[:,1]-=.003
    if bounded:
        for k,j in enumerate(hinges):
            if m.joint(j).name.endswith('_knee'):
                limits[k,0] = .05
    z_weight = 20 if bounded else 6
    ids_q = m.jnt_qposadr[balls,None]+np.arange(4)
    jp = np.empty((len(ids),3,m.nv))
    jr = np.empty((2,3,m.nv))
    jc = np.empty((3,m.nv))
    # Use each compiled self-contact pair with a small clearance so the arm
    # can move away from the thigh as weight transfers. Assist only closing gaps.
    pairs = [(int(g),int(h)) for g,h in zip(m.pair_geom1,m.pair_geom2) if floor not in (g,h)] if clearance else []
    segment = np.empty(6)
    point_jacs = np.empty((2,3,m.nv))
    ball_limits = m.jnt_range[balls,1].copy()
    wrists = [m.joint('joint_'+side+'_wrist') for side in ('left','right')]
    if pressure_shaped:
        for j in wrists:
            ball_limits[balls==j.id]-=.10
    wrist_dofs = np.concatenate([j.dofadr[0]+np.arange(3) for j in wrists])
    wrist_jac = np.eye(m.nv)[wrist_dofs]
    qs = [initial.copy()]
    achieved = [com0.copy()]
    for frame in range(1,len(time)):
        angle_goal=angles
        if attitude_delta is not None:
            angle_goal=Rotation.from_quat(angles.as_quat())
            angle_goal[free]=Rotation.from_rotvec(attitude_delta[frame])*angles[free]
        for _ in range(25):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            for k,b in enumerate(ids):
                mj.mj_jacBody(m,d,jp[k],jr[k-7] if k in (7,8) else None,b)
            mj.mj_jacSubtreeCom(m,d,jc,ids[0])
            ankle_rot = Rotation.from_matrix(d.xmat[ankles].reshape(2,3,3))
            matrices = [jp-jp[0],60*jp[7:9],18*jr,60*jc[:2],z_weight*jp[0,2],12*toe_jac]
            errors = [shape[frame]-(d.xpos[ids]-d.xpos[ids[0]]),
                      60*(feet[frame]-d.xpos[ankles]),18*(angle_goal*ankle_rot.inv()).as_rotvec(),
                      60*(com[frame]-d.subtree_com[ids[0],:2]),z_weight*(pelvis_z[frame]-d.xpos[ids[0],2]),
                      12*(initial[toe_addresses]-d.qpos[toe_addresses])]
            if swing_roll:
                # The ankle-to-toe line specifies the shoe heading. The source
                # landmarks leave rotation about that line unobserved in flight.
                projector=np.eye(3)-.995*fade[frame]*np.outer(axis,axis)
                matrices[2][free]=projector@matrices[2][free]
                errors[2][free]=projector@errors[2][free]
            if absolute_target:
                # Preserve the original registered world-space posture as closely
                # as the fixed shoes and prescribed horizontal support allow.
                # The pelvis height is already observed in the full joint target.
                matrices[0] = jp
                errors[0] = smooth[frame] - d.xpos[ids]
                matrices[4] = jp[0,2]
                errors[4] = smooth[frame,0,2] - d.xpos[ids[0],2]
            if pressure_shaped:
                restore = np.zeros(m.nv)
                mj.mj_differentiatePos(m,restore,1.,d.qpos,initial)
                matrices.append(.08*wrist_jac)
                errors.append(.08*restore[wrist_dofs])
            if follow_pelvis:
                mj.mj_jacBody(m,d,None,pelvis_jac,ids[0])
                current=Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3))
                matrices.append(2*pelvis_jac)
                errors.append(2*(orientation[frame]*current.inv()).as_rotvec())
            for g,h in pairs:
                distance = mj.mj_geomDistance(m,d,g,h,.003,segment)
                if distance>=.001:
                    continue
                direction = segment[3:]-segment[:3]
                norm = np.linalg.norm(direction)
                if norm<1e-10:
                    continue
                direction *= np.sign(distance)/norm
                for k,geom in enumerate((g,h)):
                    mj.mj_jac(m,d,point_jacs[k],None,segment[k*3:k*3+3],m.geom_bodyid[geom])
                matrices.append(15*direction@(point_jacs[1]-point_jacs[0]))
                errors.append(15*(.001-distance))
            jac = np.vstack([j.reshape(-1,m.nv) for j in matrices])
            delta = np.linalg.solve(jac.T@jac+.01*np.eye(m.nv),jac.T@np.concatenate([np.ravel(e) for e in errors]))
            delta *= min(1.,.08/max(1e-9,abs(delta).max()))
            if bounded:
                lo,hi = (limits-d.qpos[hq,None]).T
                hd = m.jnt_dofadr[hinges]
                if np.any(delta[hd]<lo) or np.any(delta[hd]>hi):
                    lower,upper = np.full(m.nv,-.08),np.full(m.nv,.08)
                    lower[hd] = np.maximum(lower[hd],lo)
                    upper[hd] = np.minimum(upper[hd],hi)
                    delta = lsq_linear(np.vstack([jac,.1*np.eye(m.nv)]),
                        np.r_[np.concatenate([np.ravel(e) for e in errors]),np.zeros(m.nv)],
                        bounds=(lower,upper),method='bvls').x
            mj.mj_integratePos(m,d.qpos,delta,1.)
            d.qpos[hq]=np.clip(d.qpos[hq],*limits.T)
            rot = Rotation.from_quat(d.qpos[ids_q],scalar_first=True).as_rotvec()
            scale = np.minimum(1.,ball_limits/np.maximum(np.linalg.norm(rot,axis=1),1e-10))
            d.qpos[ids_q]=Rotation.from_rotvec(rot*scale[:,None]).as_quat(scalar_first=True)
            if abs(delta).max()<.0002:
                break
        qs.append(d.qpos.copy())
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        achieved.append(d.subtree_com[ids[0],:2].copy())
        if swing_roll:
            attitude=Rotation.from_matrix(d.xmat[ankles[free]].reshape(3,3))
            roll.append(float((attitude*angles[free].inv()).as_rotvec()@axis))
    if swing_roll:
        pressure_evidence.update(swing_roll_rad=roll,swing_roll_axis=axis,swing_index=free)
    return dict(qpos=np.array(qs),time_s=time,desired_com_xy=com,fitted_com_xy=np.array(achieved),
                desired_pressure_xy=desired_pressure,loaded_contact_polygon_xy=hull,ankle_world_m=feet,source_rise_m=rise,source_span_s=span,**pressure_evidence)


def replay(p,bounded,clearance,pressure_shaped,absolute_target=False,follow_pressure=False,follow_pelvis=False,swing_roll=False,swing_target=None):
    held = json.loads(p.read_text())
    src,rig = Path(held['source']),Path(held['rig'])
    side = src.parent.name.split('-')[0]
    xml = rig/'actuated_model.xml'
    m = mj.MjModel.from_xml_path(str(xml))
    with np.load(p.parent/'static-fit.npz') as saved:
        start = (saved['qpos'],saved['motor_commands'],held['installation_vertical_shift_m'],.5)
    with np.load(src/'motion.npz') as f:
        raw=f['positions_y_up']
    neutral=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    fps=json.loads((src/'generation.json').read_text())['fps']
    time,original=reference(m,raw,fps)
    original[:,13]=calibrated_head(m,original,neutral)
    original[:,:,2]+=start[2]
    plan=prepare(m,*start[:2],time,original,raw,side,bounded,clearance,pressure_shaped,absolute_target,follow_pressure,follow_pelvis,swing_roll,swing_target)
    out=p.parents[1]/('pressure-transfer' if pressure_shaped else 'clearance-transfer' if clearance else 'bounded-transfer' if bounded else 'planned-transfer')
    if absolute_target:
        out = out.with_name(out.name+'-absolute')
    if follow_pressure:
        out = out.with_name(out.name+'-source-pressure')
    if follow_pelvis:
        out = out.with_name(out.name+'-pelvis-orientation')
    if swing_target:
        out=out.with_name(out.name+'-'+swing_target)
    if swing_roll:
        out = out.with_name(out.name+'-swing-roll')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'plan.npz',**plan)
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,
        head_calibration=neutral,moving_start=start,prepared_qpos=plan['qpos'])
    return score(out,src,xml,plan,time,side)


def score(out,src,xml,plan,time,side):
    m=mj.MjModel.from_xml_path(str(xml))
    report=json.loads((out/'report.json').read_text())
    hold=next(r['absolute']['hold']['interval_s'] for r in json.loads((src.parents[1]/'screen.json').read_text())['rows']
              if r['path']==str(src.relative_to(HERE)))
    with np.load(out/'trajectory.npz') as z:
        loads=z['load_N']
        stance=int(side=='right')
        single=(loads[:,stance]>0)&(loads[:,1-stance]==0)&(loads[:,2]==0)
        edges=np.flatnonzero(np.diff(np.r_[False,single,False])).reshape(-1,2)
        invalid=first_pose_violation(m,mj.MjData(m),z['qpos'],z['time_s'])
        other=np.flatnonzero(loads[:,2]>0)
        return dict(build=out.parents[1].name,source=str(src.relative_to(HERE)),source_sha256=sha256((src/'motion.npz').read_bytes()).hexdigest(),
                    rig_sha256=sha256(xml.read_bytes()).hexdigest(),plan_sha256=sha256((out/'plan.npz').read_bytes()).hexdigest(),
                    source_hold_s=hold,pressure=assess(m,plan['qpos'],time,side,hold),
                    peak_plan_edit_cm=report['fit']['peak_cm'],plan_execution_cm=report['motor_tracking']['peak_cm'],
                    source_tracking_cm=report['tracking']['peak_cm'],first_pose_violation=invalid,
                    first_nonsole_s=float(other[0]*m.opt.timestep) if len(other) else None,
                    longest_single_support_s=float(np.diff(edges).max()*m.opt.timestep) if len(edges) else 0.,
                    ended_both_loaded=bool(loads[-1,:2].min()>0 and loads[-1,2]==0),
                    sole_only_steps=report['sole_only_steps'],steps=report['steps'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bounded',action='store_true')
    parser.add_argument('--clearance',action='store_true',help='Use joint bounds and separate self-contact pairs during the fit')
    parser.add_argument('--pressure-shaped',action='store_true',help='Solve the COM trajectory for the requested moving center of pressure and leave wrist joint margin')
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(partial(replay,bounded=args.bounded or args.clearance or args.pressure_shaped,clearance=args.clearance or args.pressure_shaped,pressure_shaped=args.pressure_shaped),sorted(ROOT.glob('mri-*/*/loaded-equilibrium/report.json'))))
    (ROOT/('pressure-transfer.json' if args.pressure_shaped else 'clearance-transfer.json' if args.clearance else 'bounded-transfer.json' if args.bounded else 'planned-transfer.json')).write_text(json.dumps(rows,indent=2)+'\n')
