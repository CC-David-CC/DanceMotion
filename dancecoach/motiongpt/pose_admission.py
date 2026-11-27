"""Check a saved configuration against the rig before admitting a performance."""
import mujoco as mj
import numpy as np

from leg_geometry import knee_angles


def first_pose_violation(model, data, poses, times):
    """Return the first violation and its timestamp. All distances are in metres."""
    floor = model.geom("floor").id
    limited = np.flatnonzero(model.jnt_limited)
    hinge = limited[model.jnt_type[limited] == mj.mjtJoint.mjJNT_HINGE]
    ball = limited[model.jnt_type[limited] == mj.mjtJoint.mjJNT_BALL]
    free = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
    balls = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_BALL)
    quaternion_starts = np.r_[model.jnt_qposadr[free]+3, model.jnt_qposadr[balls]]
    for t, pose in zip(times, poses, strict=True):
        if not np.isfinite(pose).all():
            return dict(time_s=float(t), reason="nonfinite_pose")
        quaternions = pose[quaternion_starts[:, None] + np.arange(4)]
        if (abs(np.linalg.norm(quaternions, axis=1)-1)>1e-6).any():
            return dict(time_s=float(t), reason="invalid_rotation")
        angles = pose[model.jnt_qposadr[hinge]]
        q = pose[model.jnt_qposadr[ball, None] + np.arange(4)]
        rotations = 2*np.arctan2(np.linalg.norm(q[:, 1:], axis=1), abs(q[:, 0]))
        joints = np.r_[hinge, ball]
        values = np.r_[angles, rotations]
        bounds = model.jnt_range[joints]
        # Ignore only roundoff at a hard limit. Values are radians.
        outside = np.flatnonzero((values < bounds[:, 0]-1e-6) | (values > bounds[:, 1]+1e-6))
        if len(outside):
            i = outside[0]
            return dict(time_s=float(t), reason="joint_limit", joint=model.joint(joints[i]).name,
                        angle_rad=float(values[i]), range_rad=bounds[i].tolist())
        data.qpos[:] = pose
        mj.mj_fwdPosition(model, data)
        for contact in data.contact:
            # The model uses compliant contacts. Allow 1 mm solver indentation.
            if contact.dist < -.001:
                names = [model.geom(int(g)).name for g in contact.geom]
                return dict(time_s=float(t), reason="floor_penetration" if floor in contact.geom
                            else "self_penetration", geoms=names, depth_m=float(-contact.dist))
    return None


def standing_reference(model, data, knee_angle):
    """Bend both knees inside their stops while leaving both soles level."""
    mj.mj_kinematics(model, data)
    ankle = model.body("body_left_ankle").id
    home = data.xpos[ankle].copy()
    for side in ("left", "right"):
        hip = model.joint(f"joint_{side}_hip").qposadr[0]
        data.qpos[hip:hip+4] = [np.cos(knee_angle/4), np.sin(knee_angle/4), 0, 0]
        data.qpos[model.joint(f"joint_{side}_knee").qposadr] = knee_angle
        data.qpos[model.joint(f"joint_{side}_ankle").qposadr] = knee_angle/2
    mj.mj_kinematics(model, data)
    data.qpos[:3] += home-data.xpos[ankle]
    mj.mj_kinematics(model, data)


def knee_stance_keys(model,ids,generated):
    # Use the mean generated bilateral flexion at each source key; maintain
    # level planted soles and upright torso. Preserve arm paths at the shoulders.
    keys=np.empty_like(generated)
    data=mj.MjData(model)
    for i,angle in enumerate(knee_angles(generated).mean(axis=1)):
        data.qpos[:]=model.qpos0
        standing_reference(model,data,max(.06,angle))
        keys[i]=data.xpos[ids]
    for shoulder,elbow,wrist in ((14,16,18),(15,17,19)):
        keys[:,[elbow,wrist]]=keys[:,shoulder,None]+generated[:,[elbow,wrist]]-generated[:,shoulder,None]
    return keys
