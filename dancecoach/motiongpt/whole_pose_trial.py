"""Fit an articulated reference, then drive only bounded motors in the free-root model."""
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pose_admission import standing_reference, knee_stance_keys
from motion_contacts import FOOT_POINTS, contact_targets
from world_reference import BODIES,calibrated_head,reference,sample
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/mujoco_step36"))
from posture_control import GAINS


def fit(model, ids, path, planted, source_stance, center, anchors=None, initial_pose=None):
    k=mj.MjData(model)
    k.qpos[:]=model.qpos0
    mj.mj_kinematics(model,k)
    ankles=ids[7:9]
    rest=k.xpos[ankles].copy()
    foot_orientations=[Rotation.identity(),Rotation.identity()]
    if source_stance:
        for i,(ankle,toe) in enumerate(((7,10),(8,11))):
            rest[i,:2]=path[0,ankle,:2]
            ray=path[0,toe]-path[0,ankle]
            foot_orientations[i]=Rotation.from_euler("z",np.arctan2(-ray[0],ray[1]))
    jac=np.empty((len(ids),3,model.nv))
    if initial_pose is not None:
        k.qpos[:]=initial_pose
    seed=k.qpos.copy()
    regularizer=.012
    result=[]
    for tick,points in enumerate(path):
        prior=k.qpos.copy()
        for _ in range(30):
            mj.mj_fwdPosition(model,k)
            err=points-k.xpos[ids]
            for i,body in enumerate(ids):
                mj.mj_jacBody(model,k,jac[i],None,body)
            matrix=jac.reshape(-1,model.nv)
            residual=err.ravel()
            if anchors is not None:
                active=np.flatnonzero(np.isfinite(anchors[tick,:,0]))
                joints=np.asarray(FOOT_POINTS)[active]
                matrix=np.vstack([matrix,8*jac[joints].reshape(-1,model.nv)])
                residual=np.concatenate([residual,8*(anchors[tick,active]-k.xpos[np.asarray(ids)[joints]]).ravel()])
            elif planted:
                add=[];errors=[]
                for ankle,home,orientation in zip(ankles,rest,foot_orientations):
                    jp=np.empty((3,model.nv));jr=np.empty_like(jp)
                    mj.mj_jacBody(model,k,jp,jr,ankle)
                    rotation=Rotation.from_matrix(k.xmat[ankle].reshape(3,3))
                    add.extend([15*jp,3*jr])
                    errors.extend([15*(home-k.xpos[ankle]),3*(orientation*rotation.inv()).as_rotvec()])
                if center:
                    cj=np.zeros((3,model.nv))
                    mj.mj_jacSubtreeCom(model,k,cj,ids[0])
                    # Keep the planned COM above the middle of the stance so that
                    # the feet have braking margin in both directions.
                    midpoint=rest[:,:2].mean(0)+[0,.035]
                    errors.append(10*(midpoint-k.subtree_com[ids[0],:2]))
                    add.append(10*cj[:2])
                matrix=np.vstack([matrix,*add]); residual=np.concatenate([residual,*errors])
            dq=np.zeros(model.nv)
            dq0=np.zeros_like(dq)
            mj.mj_differentiatePos(model,dq,1.,k.qpos,prior)
            mj.mj_differentiatePos(model,dq0,1.,k.qpos,seed)
            delta=np.linalg.solve(matrix.T@matrix+np.eye(model.nv)*(.001+regularizer**2),
                                  matrix.T@residual+regularizer**2*dq+.00002*dq0)
            mj.mj_integratePos(model,k.qpos,delta,min(1.,.15/max(1e-10,abs(delta).max())))
            for j in np.flatnonzero(model.jnt_limited):
                a=model.jnt_qposadr[j]
                if model.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE:
                    k.qpos[a]=np.clip(k.qpos[a],*model.jnt_range[j])
                elif model.jnt_type[j]==mj.mjtJoint.mjJNT_BALL:
                    rot=Rotation.from_quat(k.qpos[a:a+4],scalar_first=True).as_rotvec()
                    angle=np.linalg.norm(rot)
                    if angle>model.jnt_range[j,1]:
                        k.qpos[a:a+4]=Rotation.from_rotvec(rot*model.jnt_range[j,1]/angle).as_quat(scalar_first=True)
            if abs(delta).max()<.0001:break
        result.append(k.qpos.copy())
    return np.array(result)


def run(trial,src,out,planted,source_stance,feedback,lqr,center,cartesian,arm_phrase=False,speed=1.,hold=False,knee_bend=False,motion_contacts=False,head_calibration=None,installed_hold=None,equilibrium_ctrl=None,moving_start=None,prepared_qpos=None,planned_torques=None,record_native=False,step_observer=None,restart_ramp_s=None,right_foot_feedback_s=None):
    report=json.loads((trial/"report.json").read_text())
    if equilibrium_ctrl is not None and installed_hold is None:
        raise ValueError("Static inverse dynamics requires a fitted and installed hold")
    m=mj.MjModel.from_xml_path(str(trial/"actuated_model.xml"))
    if planned_torques is not None and (prepared_qpos is None or planned_torques.shape != (len(prepared_qpos),m.nu)
                                        or not np.isfinite(planned_torques).all()):
        raise ValueError("Expected finite motor efforts for each prepared pose")
    ids=[m.body("body_"+b).id for b in BODIES]
    rate=json.loads((src/"generation.json").read_text())["fps"]
    with np.load(src/"motion.npz") as f:times,expected=reference(m,f["positions_y_up"],rate)
    out.mkdir(exist_ok=True,parents=True)
    if not 0 < speed <= 1: raise ValueError("speed must be in (0, 1]")
    rate*=speed
    times=times/speed
    historical = expected.copy()
    if head_calibration is not None:
        expected[:,13] = calibrated_head(m, expected, head_calibration)
    generated=expected.copy()
    if arm_phrase:
        # A new stationary-base choreography target. Preserve both generated
        # arm paths relative to their shoulders and measure the edit explicitly.
        neutral=mj.MjData(m)
        standing_reference(m,neutral,.06)
        expected[:]=neutral.xpos[ids]
        for shoulder,elbow,wrist in ((14,16,18),(15,17,19)):
            expected[:,[elbow,wrist]] += (
                generated[:,[elbow,wrist]]-generated[:,shoulder,None]
                -(neutral.xpos[[ids[elbow],ids[wrist]]]-neutral.xpos[ids[shoulder]]))
    if knee_bend:
        expected=knee_stance_keys(m,ids,generated)
    if hold:
        expected[:]=expected[0].copy()
    anchors=None
    if prepared_qpos is not None and moving_start is None:
        raise ValueError("A prepared balance requires its loaded initial state")
    if motion_contacts and prepared_qpos is None:
        rest=mj.MjData(m)
        if moving_start is not None:
            rest.qpos[:]=moving_start[0]
        mj.mj_kinematics(m,rest)
        with np.load(src/"motion.npz") as raw:
            anchors=contact_targets(raw["features"],expected,rest.xpos[ids])
        anchor_key="anchors_installed_world_m" if moving_start is not None else "anchors_m_before_installation"
        np.savez_compressed(out/"contact-plan.npz",**{anchor_key:anchors},source_time_s=times,body_slots=FOOT_POINTS)
    if moving_start is not None:
        if hold or installed_hold is not None or not motion_contacts:
            raise ValueError("A moving start requires a dynamic contact plan")
        initial, initial_ctrl, source_height, ramp_s = moving_start
        if ramp_s <= 0:
            raise ValueError("Expected a positive transition time")
        # IK lives in the installed world. Score the same source registration
        # for every tick, including frames during the initial torque transition.
        placed=expected.copy()
        placed[:,:,2]+=source_height
        if prepared_qpos is not None:
            q=np.array(prepared_qpos,copy=True)
            if q.shape!=(len(times),m.nq) or not np.isfinite(q).all():
                raise ValueError("Expected a finite installed trajectory on the source clock")
            np.testing.assert_allclose(q[0],initial,rtol=0,atol=1e-12)
        else:
            q=fit(m,ids,placed,planted,source_stance,center,anchors,initial)
            tangent=np.empty(m.nv)
            for i in np.flatnonzero(times<ramp_s):
                a=times[i]/ramp_s
                mj.mj_differentiatePos(m,tangent,1.,initial,q[i])
                q[i]=initial
                mj.mj_integratePos(m,q[i],tangent,a**3*(10-15*a+6*a*a))
    elif installed_hold is None:
        q=fit(m,ids,expected,planted,source_stance,center,anchors)
    else:
        if not hold:
            raise ValueError("An installed starting pose is only supported for a static hold")
        pose, source_height = installed_hold
        q=np.repeat(np.asarray(pose)[None, :], len(times), axis=0)
    v=np.zeros((len(q),m.nv))
    for i in range(len(q)-1):mj.mj_differentiatePos(m,v[i],1/rate,q[i],q[i+1])
    accel=np.gradient(v,1/rate,axis=0)
    d=mj.MjData(m)
    k=mj.MjData(m)
    dt=m.opt.timestep
    dofs=[];gains=[]
    for i in range(m.nu):
        joint,axis=m.actuator(i).name.removeprefix("torque_").rsplit("_",1)
        dofs.append(m.joint("joint_"+joint).dofadr[0]+int(axis))
        kind=joint.split("_")[-1]
        gains.append(GAINS[kind][0]*(2 if kind in ("elbow","shoulder") else 1))
    dofs=np.array(dofs);gains=np.array(gains)*report['mass_kg']/70*report["body_scale"]
    soles={i for i in range(m.ngeom) if m.geom(i).name.startswith("sole_")}
    floor=m.geom("floor").id
    d.qpos[:]=q[0]
    mj.mj_forward(m,d)
    # Set the initial sole flush to the ground once, and apply the same installation
    # transform to the complete reference. The root evolves freely after release.
    correction=min(mj.mj_geomDistance(m,d,floor,g,1.,None) for g in soles)
    # Seat the compliant soles 0.2 mm into contact before releasing the root.
    correction+=.0002
    if installed_hold is None and moving_start is None:
        q[:,2]-=correction
    else:
        # The constrained fit already placed both shoes in floor coordinates.
        correction=-source_height
    expected[:,:,2]-=correction;generated[:,:,2]-=correction
    d.qpos[:]=q[0]
    mj.mj_forward(m,d)
    error=np.zeros(m.nv);wrench=np.zeros(6)
    jac=np.zeros((2,3,m.nv));com_jac=np.zeros((3,m.nv))
    points=[d.xpos[ids].copy()];commands=[points[0].copy()];ticks=[0.];forces=[d.actuator_force.copy()];states=[d.qpos.copy()]
    count=round(len(q)/rate/dt)
    load=np.zeros((count,3))
    native_states=np.empty((count+1,m.nq)) if record_native or planned_torques is not None else None
    if native_states is not None:
        native_states[0]=d.qpos
    if cartesian:
        rotation_jac=np.zeros_like(jac)
        landmark_jac=np.empty((len(ids),3,m.nv))
        ref_jac=np.empty_like(landmark_jac)
        elasticity=np.array([1600,500,500,400,800,800,400,800,800,800,300,300,300,600,400,400,400,400,450,450])
        stiffness=elasticity*report["mass_kg"]/70
    if lqr:
        from contact_lqr import ContactLQR
        regulator=ContactLQR(m)
    if feedback:
        probe=mj.MjData(m)
        sensitivity=np.zeros((2*m.nv,m.nu))
        priority=np.ones(m.nv)
        priority[:3]=8.
        priority[3:6]=3.
        correction_torque=np.zeros(m.nu)
        speed_gain=24.
        position_gain=180.
    for step in range(count):
        t=step*dt;i=min(int(t*rate),len(q)-1)
        k.qpos[:]=q[i]
        mj.mj_integratePos(m,k.qpos,v[i],t-times[i])
        k.qvel[:]=v[i]
        mj.mj_forward(m,k)
        mj.mj_subtreeVel(m,k)
        mj.mj_differentiatePos(m,error,1.,d.qpos,k.qpos)
        d.ctrl[:]=gains*error[dofs]-m.actuator_biasprm[:,2]*v[i,dofs]+k.qfrc_bias[dofs]
        static_fraction=0.
        ramp_time=t-restart_ramp_s if restart_ramp_s is not None and t>=restart_ramp_s else t
        if moving_start is not None and ramp_time<ramp_s:
            a=ramp_time/ramp_s
            static_fraction=1.-a**3*(10-15*a+6*a*a)
            d.ctrl[:]+=static_fraction*(initial_ctrl-k.qfrc_bias[dofs])
        if equilibrium_ctrl is not None:
            d.ctrl[:]=gains*error[dofs]+equilibrium_ctrl
        if planned_torques is not None:
            frac=np.clip((t-times[i])*rate,0,1)
            effort=(1-frac)*planned_torques[i]+frac*planned_torques[min(i+1,len(q)-1)]
            effort=(1-static_fraction)*effort+static_fraction*initial_ctrl
            d.ctrl[:]=gains*error[dofs]-m.actuator_biasprm[:,2]*v[i,dofs]+effort
        elif planted:
            inertial=np.empty(m.nv)
            mj.mj_mulM(m,k,inertial,np.clip(accel[i],-80.,80.))
            d.ctrl[:]+=inertial[dofs]
        support=load[step-1,:2]
        if support.sum()>20:
            mj.mj_subtreeVel(m,d)
            mj.mj_jacSubtreeCom(m,d,com_jac,ids[0])
            cop = d.subtree_com[ids[0],:2]+.6*(d.subtree_com[ids[0],:2]-k.subtree_com[ids[0],:2])+.28*(d.subtree_linvel[ids[0],:2]-k.subtree_linvel[ids[0],:2])
            for side,ankle in enumerate((ids[7],ids[8])):
                contact=d.xpos[ankle].copy();contact[2]=0
                if planted:
                    contact[1]+=np.clip(cop[1]-contact[1],-.055,.15)*report["body_scale"]
                mj.mj_jac(m,d,jac[side],rotation_jac[side] if cartesian else None,contact,ankle)
            shares=support/support.sum()
            if planted and support.min()>1:
                foot_x=d.xpos[ids[7:9],0]
                right=np.clip((cop[0]-foot_x[0])/max(.05,foot_x[1]-foot_x[0]),.01,.99)
                shares=np.array([1-right,right])
            relative=com_jac-np.einsum("s,sij->ij",shares,jac)
            velocity_error=d.subtree_linvel[ids[0]]
            if planned_torques is not None:
                velocity_error=velocity_error-k.subtree_linvel[ids[0]]
            force=(1200*(k.subtree_com[ids[0]]-d.subtree_com[ids[0]])-450*velocity_error)*report["mass_kg"]/70
            d.ctrl[:]+=relative[:,dofs].T@force
            if cartesian:
                # World-position feedback via internal joint torques using each
                # loaded shoe as a support frame (including foot rotation).
                for j,body in enumerate(ids):
                    mj.mj_jacBody(m,d,landmark_jac[j],None,body)
                    mj.mj_jacBody(m,k,ref_jac[j],None,body)
                velocity=(ref_jac@k.qvel)-(landmark_jac@d.qvel)
                corrective=stiffness[:,None]*(k.xpos[ids]-d.xpos[ids])+(.09*stiffness[:,None])*velocity
                if right_foot_feedback_s is not None and t>=right_foot_feedback_s:
                    ankle,toe=8,11
                    offset=k.xpos[ids[toe]]-k.xpos[ids[ankle]]-(d.xpos[ids[toe]]-d.xpos[ids[ankle]])
                    force=(1800*offset+75*(velocity[toe]-velocity[ankle]))*report['mass_kg']/70
                    strength=min(1.,(t-right_foot_feedback_s)/.25)*np.clip(support[1]/100.,0,1)
                    d.ctrl[:]+=strength*(landmark_jac[toe]-landmark_jac[ankle])[:,dofs].T@force
                relative=landmark_jac.copy()
                for side,foot in enumerate(ids[7:9]):
                    origin=d.xpos[foot].copy();origin[2]=0
                    if planted: origin[1]+=np.clip(cop[1]-origin[1],-.055,.15)*report["body_scale"]
                    lever=d.xpos[ids]-origin
                    rotating=np.cross(rotation_jac[side].T[None,:,:],lever[:,None,:]).transpose(0,2,1)
                    relative-=shares[side]*(jac[side]+rotating)
                d.ctrl[:]+=np.einsum("ijk,ij->k",relative,corrective)[dofs]
            # Static weight reaction split by sole load at the ankle locations.
            if equilibrium_ctrl is None and planned_torques is None:
                d.ctrl[:]-=(1.-static_fraction)*m.body_mass.sum()*9.81*(shares@jac[:,2,dofs])
        if lqr:
            if step%100==0:
                regulator.update(m,d,ids,dofs,gains)
            d.ctrl[:]+=np.clip(regulator.gain@np.r_[error,v[i]-d.qvel],-m.actuator_forcerange[:,1],m.actuator_forcerange[:,1])
        if feedback and step%4==0:
            mj.mj_copyData(probe,m,d)
            # Linearize the actual contact solver and implicit motor damping at the
            # current state. Only real, bounded joint motors can enter this solve.
            mj.mjd_transitionFD(m,probe,.05,False,None,sensitivity,None,None)
            mj.mj_copyData(probe,m,d)
            mj.mj_step(m,probe)
            actual_accel=(probe.qvel-d.qvel)/dt
            needed=accel[i]+position_gain*error+speed_gain*(v[i]-d.qvel)
            weights=priority[:,None]*sensitivity[m.nv:]/dt
            scale=m.actuator_forcerange[:,1]
            weighted=weights*scale
            adjustment=np.linalg.solve(weighted.T@weighted+2.*np.eye(m.nu),weighted.T@(priority*(needed-actual_accel)))
            correction_torque=scale*np.clip(adjustment,-.7,.7)
        if feedback:
            d.ctrl[:]+=correction_torque
        if not np.isfinite(d.ctrl).all(): raise ValueError("Nonfinite motor command")
        mj.mj_step(m,d)
        if step_observer is not None:
            step_observer(m,d,step)
        if native_states is not None:
            native_states[step+1]=d.qpos
        for idx,c in enumerate(d.contact):
            if floor in c.geom:
                g=next(int(g) for g in c.geom if g!=floor);mj.mj_contactForce(m,d,idx,wrench)
                load[step, int(m.geom(g).name.startswith("sole_right")) if g in soles else 2]+=wrench[0]
        if (step+1)%round(.02/dt)==0:
            mj.mj_forward(m,d);ticks.append((step+1)*dt);points.append(d.xpos[ids].copy())
            j=min(int(ticks[-1]*rate),len(q)-1)
            k.qpos[:]=q[j];mj.mj_integratePos(m,k.qpos,v[j],ticks[-1]-times[j]);mj.mj_kinematics(m,k)
            commands.append(k.xpos[ids].copy());forces.append(d.actuator_force.copy());states.append(d.qpos.copy())
    truth=sample(times,expected,ticks)
    straight_line=truth.copy()
    if arm_phrase:
        # Interpolate on the articulated rig between keyframes. Straight lines
        # between Cartesian wrist locations cut inside a rotating forearm's arc.
        # Retain endpoint IK residuals so a poor keyframe fit still fails.
        fk_at_keys=[]
        for pose in q:
            k.qpos[:]=pose
            mj.mj_kinematics(m,k)
            fk_at_keys.append(k.xpos[ids].copy())
        truth=np.asarray(commands)+sample(times,expected-np.array(fk_at_keys),ticks)
    generated_truth=sample(times,generated,ticks)
    arrays=dict(landmarks=BODIES,straight_line=straight_line,generated=generated_truth,time_s=ticks,expected=truth,command=commands,actual=points,force_nm=forces,qpos=states,source_qpos=q,load_N=load)
    np.savez_compressed(out/"trajectory.npz",**arrays)
    if native_states is not None:
        np.savez_compressed(out/"native-poses.npz",qpos=native_states,time_s=np.arange(count+1)*dt)
    def stats(a,b):
        e=np.linalg.norm(np.asarray(a)-b,axis=-1)*100
        return dict(peak_cm=float(e.max()),final_peak_cm=float(e[-1].max()),mean_cm=float(e.mean()),
                    per_joint_max_cm=dict(zip(BODIES,e.max(0).tolist())),passed=bool(np.all(e<1)))
    summary=dict(source=str(src),rig=str(trial),installation_vertical_shift_m=-correction,
                 motion_contacts=motion_contacts,knee_bend=knee_bend,stance_knee_rad=.06 if arm_phrase else 0.,straight_line_tracking=stats(points,straight_line),arm_phrase=arm_phrase,hold=hold,playback_speed=speed,generated_tracking=stats(points,generated_truth),reference_edit=stats(truth,generated_truth),tracking=stats(points,truth),motor_tracking=stats(points,np.array(commands)),fit=stats(commands,truth),
                 sole_only_steps=int(((load[:,:2].sum(1)>0)&(load[:,2]==0)).sum()),steps=count)
    if head_calibration is not None:
        summary["head_calibration_chest_local"] = np.asarray(head_calibration).tolist()
        historical[:,:,2] -= correction
        summary["original_landmark_tracking"] = stats(points, sample(times,historical,ticks))
    if moving_start is not None:
        summary["loaded_start_transition_s"]=ramp_s
    if prepared_qpos is not None:
        summary["prepared_joint_reference"]=True
    (out/"report.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(out,summary["tracking"]["peak_cm"],summary["motor_tracking"]["peak_cm"],summary["sole_only_steps"],count)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rig_trial","source","output"):p.add_argument(name,type=Path)
    p.add_argument("--planted",action="store_true")
    p.add_argument("--source-stance",action="store_true")
    p.add_argument("--contact-feedback",action="store_true")
    p.add_argument("--lqr",action="store_true")
    p.add_argument("--center",action="store_true")
    p.add_argument("--cartesian",action="store_true")
    p.add_argument("--arm-phrase",action="store_true")
    p.add_argument("--speed",type=float,default=1.)
    p.add_argument("--hold",action="store_true")
    p.add_argument("--knee-bend",action="store_true")
    p.add_argument("--motion-contacts",action="store_true")
    p.add_argument("--head-calibration",type=Path,help="JSON with a neutral_ray in chest coordinates")
    a=p.parse_args()
    neutral_ray=json.loads(a.head_calibration.read_text())["neutral_ray"] if a.head_calibration else None
    run(a.rig_trial,a.source,a.output,a.planted or a.source_stance or a.motion_contacts,a.source_stance,a.contact_feedback,a.lqr,a.center,a.cartesian,a.arm_phrase or a.knee_bend,a.speed,a.hold,a.knee_bend,a.motion_contacts,neutral_ray)
