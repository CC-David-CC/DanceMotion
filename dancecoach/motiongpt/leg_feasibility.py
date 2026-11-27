"""Necessary foot geometry condition for the current planar lower-leg rig."""
import mujoco as mj
import numpy as np


def planar_leg_bound_cm(m,target):
    lower_bounds=[]
    for side,ii in (("left",[1,4,7,10]),("right",[2,5,8,11])):
        body=m.body("body_"+side+"_toe").id
        hip=m.body("body_"+side+"_hip").id
        while body!=hip:
            assert body and abs(m.body_pos[body,0])<1e-9
            np.testing.assert_allclose(m.body_quat[body],[1,0,0,0])
            for j in range(m.body_jntadr[body],m.body_jntadr[body]+m.body_jntnum[body]):
                assert m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE
                assert abs(m.jnt_axis[j,0])>1-1e-9 and abs(m.jnt_pos[j,0])<1e-9
            body=m.body_parentid[body]
        pts=target[:,ii]
        # Minimum RMS distance of the four points to any plane. The maximum
        # position error of a planar leg cannot be smaller than this number.
        sigma=np.linalg.svd(pts-pts.mean(1,keepdims=True),compute_uv=False)
        lower_bounds.append(100*sigma[:,-1]/2)
    return np.max(lower_bounds,axis=0)
