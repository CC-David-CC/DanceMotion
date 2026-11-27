"""Fit a loaded double-support pose and apply its static inverse-dynamics motor commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from omni_alignment import HERE,run
from pose_admission import first_pose_violation
from world_reference import BODIES

ROOT = HERE/'omni-trunk-physics/level-shoe-screen'


def installed_commands(folder,plan):
    if 'initial_ctrl' in plan:
        return plan['initial_ctrl']
    with np.load(folder.parent/'loaded-equilibrium/static-fit.npz') as start:
        np.testing.assert_allclose(start['qpos'],plan['qpos'][0],atol=1e-12,rtol=0)
        return start['motor_commands']


def native_hold_check(model,folder,target):
    data = mj.MjData(model)
    ids = [model.body('body_'+name).id for name in BODIES]
    with np.load(folder/'native-poses.npz') as trace:
        poses,times = trace['qpos'],trace['time_s']
    violation = first_pose_violation(model,data,poses,times)
    peak = 0.
    for pose in poses:
        data.qpos[:] = pose
        mj.mj_kinematics(model,data)
        peak = max(peak,float(np.linalg.norm(data.xpos[ids]-target,axis=1).max()))
    return violation,dict(checked_native_states=len(times),native_peak_cm=100*peak)


def static_fit(m, seed, target, loaded_shoes, loaded_pose=None, *, limit_ball_angles=False,minimize_peak=False,peak_order=12):
    d = mj.MjData(m)
    ids = [m.body('body_'+b).id for b in BODIES]
    weight = m.body_mass.sum()*9.81
    dofs = list(range(6))
    bounds = [(-.2,.2)]*3+[(-.4,.4)]*3
    for j in range(1,m.njnt):
        joint = m.joint(j)
        adr = int(joint.dofadr[0])
        if joint.type[0] == mj.mjtJoint.mjJNT_HINGE:
            angle = seed[int(joint.qposadr[0])]
            pad = .003
            lo,hi = joint.range
            dofs.append(adr)
            bounds.append((lo+pad-angle,hi-pad-angle))
        elif joint.type[0] == mj.mjtJoint.mjJNT_BALL:
            dofs.extend(range(adr,adr+3))
            bounds.extend([(-.35,.35)]*3)
    direction = np.zeros(m.nv)
    scale = np.r_[np.ones(3),np.full(3,4.)]/weight
    lower,upper = np.array(bounds).T
    start = np.clip(np.zeros(len(dofs)),lower+1e-8,upper-1e-8)

    def evaluate(x):
        d.qpos[:] = seed
        direction[dofs] = x
        mj.mj_integratePos(m,d.qpos,direction,1.)
        d.qacc[:] = 0.
        mj.mj_inverse(m,d)
        # Scale the unactuated wrench by weight and a 25 cm moment arm.
        return (100*(d.xpos[ids]-target),d.qfrc_inverse[:6]*scale)

    # Contact forces arise from the actual compliant shoe meshes. The final
    # residual pushes the required free-root wrench toward zero, in SI units.
    dz = 0.
    if loaded_shoes:
        balls = np.flatnonzero((m.jnt_type==mj.mjtJoint.mjJNT_BALL)&m.jnt_limited)
        addresses = m.jnt_qposadr[balls,None]+np.arange(4)
        radii = m.jnt_range[balls,1]-.003
        ankle_ids = [m.body(f'body_{side}_ankle').id for side in ('left','right')]
        toe_joints = [m.joint(f'joint_{side}_mtp').qposadr[0] for side in ('left','right')]
        def shoe_pose():
            normals = d.xmat[ankle_ids].reshape(2,3,3)[:,2,:2]
            return np.r_[d.xpos[ankle_ids,2],normals.ravel(),d.qpos[toe_joints]]
        d.qpos[:] = seed if loaded_pose is None else loaded_pose
        mj.mj_kinematics(m,d)
        loaded = shoe_pose()
        peak_scale=None
        def geometry(x):
            d.qpos[:] = seed
            direction[dofs] = x[:-1]
            mj.mj_integratePos(m,d.qpos,direction,1.)
            beyond = np.empty(0)
            if limit_ball_angles:
                # Bounds on three tangent increments do not bound their composed rotation.
                vectors = Rotation.from_quat(d.qpos[addresses],scalar_first=True).as_rotvec()
                angles = np.linalg.norm(vectors,axis=1)
                beyond = np.maximum(angles-radii,0.)
                scale = np.minimum(1.,radii/np.maximum(angles,1e-12))
                d.qpos[addresses] = Rotation.from_rotvec(vectors*scale[:,None]).as_quat(scalar_first=True)
            mj.mj_kinematics(m,d)
            errors = 100*(d.xpos[ids]-target-[0.,0.,x[-1]])
            importance = np.maximum(.1,np.linalg.norm(errors,axis=1))**2
            if peak_scale is not None:
                importance = np.maximum(.1,np.linalg.norm(errors,axis=1))**peak_exponent/peak_scale**(peak_exponent-2)
            # Both ankle heights, sole tilts, and toe angles from the stable
            # loaded pose. Horizontal location and shoe yaw can change.
            return np.r_[(importance[:,None]*errors).ravel(),
                         (shoe_pose()-loaded)*[4000,4000,200,200,200,200,100,100],.04*x,10*beyond]
        geom = least_squares(geometry,np.r_[start,0.],bounds=(np.r_[lower,-.1],np.r_[upper,.1]),
                             max_nfev=250,ftol=1e-9,xtol=1e-9)
        geometry(geom.x)
        if minimize_peak:
            if peak_order not in (12,24):
                raise ValueError('Expected a twelfth- or twenty-fourth-power finishing objective')
            for peak_exponent in ([5,11] if peak_order==24 else [5]):
                # Maintain the same weight at the previous worst landmark at each stage.
                peak_scale=max(.1,100*np.linalg.norm(d.xpos[ids]-target-[0.,0.,geom.x[-1]],axis=1).max())
                geom=least_squares(geometry,geom.x,bounds=(np.r_[lower,-.1],np.r_[upper,.1]),
                                   max_nfev=250,ftol=1e-9,xtol=1e-9)
                geometry(geom.x)
        dz = geom.x[-1]
        fitted = d.qpos.copy()
        attitude = Rotation.from_quat(fitted[3:7],scalar_first=True)
        def root_wrench(delta):
            d.qpos[:] = fitted
            d.qpos[2] += delta[0]
            tilt = Rotation.from_rotvec([*delta[1:],0.])
            d.qpos[3:7] = (tilt*attitude).as_quat(scalar_first=True)
            d.qacc[:] = 0.
            mj.mj_inverse(m,d)
            torque_world = d.xmat[ids[0]].reshape(3,3)@d.qfrc_inverse[3:6]
            return np.r_[d.qfrc_inverse[2],4*torque_world[:2]]/weight
        root = least_squares(root_wrench,np.zeros(3),bounds=(-.03,.03),max_nfev=140,
                             xtol=1e-13,gtol=1e-11,ftol=1e-12)
        root_wrench(root.x)
        error = 100*(d.xpos[ids]-target-[0.,0.,dz])
    else:
        for strength in (3.,100.):
            def residual(x):
                error,wrench = evaluate(x)
                importance = np.maximum(1.,np.linalg.norm(error,axis=1))
                return np.r_[(importance[:,None]*error).ravel(), strength*wrench,.08*x]
            solution = least_squares(residual,start,bounds=(lower,upper),max_nfev=100,
                                     ftol=2e-7,xtol=1e-9)
            start = solution.x
        error,_ = evaluate(start)
    q = d.qpos.copy()
    wrench = d.qfrc_inverse.copy()
    mj.mj_forward(m,d)
    # Resolve generalized joint torques through the compiled transmissions.
    moment = np.zeros((m.nu,m.nv))
    mj.mju_sparse2dense(moment,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
    ctrl = np.linalg.lstsq(moment.T,wrench,rcond=None)[0]
    unsupported = wrench-moment.T@ctrl
    return q,ctrl,dict(source_height_adjustment_m=float(dz),fit_peak_cm=float(np.linalg.norm(error,axis=1).max()),
        unactuated_force_N=unsupported[:3].tolist(),unactuated_moment_Nm=unsupported[3:6].tolist(),
        motor_residual_Nm=float(np.abs(unsupported[6:]).max()),
        max_motor_capacity_fraction=float(np.max(abs(ctrl)/m.actuator_forcerange[:,1])))


def replay(p,loaded_shoes,level_start,*,limit_ball_angles=False,loaded_template=None,minimize_peak=False,peak_order=12):
    old = json.loads(p.read_text())
    rig,src = Path(old['rig']),Path(old['source'])
    m = mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    mode = 'level-start-equilibrium' if level_start else ('loaded-equilibrium' if loaded_shoes else 'equilibrium')
    out = p.parents[1]/mode
    out.mkdir(exist_ok=True)
    with np.load(p.parent/'trajectory.npz') as z:
        target = z['expected'][0]
        loaded_pose=z['qpos'][-1] if loaded_template is None else loaded_template
        q,ctrl,info = static_fit(m,z['qpos'][0 if level_start else -1],target,loaded_shoes,loaded_pose,
                                 limit_ball_angles=limit_ball_angles,minimize_peak=minimize_peak,peak_order=peak_order)
    target = target.copy()
    target[:,2] += info['source_height_adjustment_m']
    np.savez_compressed(out/'static-fit.npz',qpos=q,motor_commands=ctrl,target_m=target)
    head = json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    run(rig,src,out,True,True,False,False,False,True,hold=True,head_calibration=head,
        installed_hold=(q,old['installation_vertical_shift_m']+info['source_height_adjustment_m']),equilibrium_ctrl=ctrl,
        record_native=limit_ball_angles)
    r = json.loads((out/'report.json').read_text())
    with np.load(out/'trajectory.npz') as z:
        np.testing.assert_allclose(z['expected'][0],target,atol=1e-7)
        errors = np.linalg.norm(z['actual']-target,axis=2)*100
        if limit_ball_angles:
            violation,checks = native_hold_check(m,out,target)
            info.update(checks)
        else:
            violation = first_pose_violation(m,mj.MjData(m),z['qpos'],z['time_s'])
        frac = z['load_N'][:,:2]/(m.body_mass.sum()*9.81)
        return dict(build=p.parents[2].name,source=str(src.relative_to(HERE)),**info,
                    sim_peak_cm=float(errors.max()),final_peak_cm=float(errors[-1].max()),
                    max_motor_tracking_cm=r['motor_tracking']['peak_cm'],
                    min_load_fraction_each_foot=frac.min(axis=0).tolist(),
                    sole_only_steps=r['sole_only_steps'],steps=r['steps'],first_pose_violation=violation)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loaded-shoes',action='store_true')
    parser.add_argument('--level-start',action='store_true',help='Seed the loaded-shoe fit with the original level-foot IK pose')
    args = parser.parse_args()
    if args.level_start and not args.loaded_shoes:
        parser.error('--level-start requires --loaded-shoes')
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(partial(replay,loaded_shoes=args.loaded_shoes,level_start=args.level_start),sorted(ROOT.glob('mri-*/*/level/report.json'))))
    (ROOT/('level-start-equilibrium.json' if args.level_start else ('loaded-equilibrium.json' if args.loaded_shoes else 'equilibrium.json'))).write_text(json.dumps(result,indent=2)+'\n')
