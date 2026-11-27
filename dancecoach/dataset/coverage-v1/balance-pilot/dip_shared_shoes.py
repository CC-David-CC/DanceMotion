"""Fit one loaded shoe placement per continuous support phase jointly with the moving body."""
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from dart_double_support import enforce_ranges
from world_reference import BODIES


def fit(m,states,target,loads,gain,tilt_limit,*,support="left"):
    swing = ("right","left").index(support)
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    feet=ids[7:9]
    blocked=[m.joint('joint_'+s+'_mtp').dofadr[0] for s in ('left','right')]
    dofs=np.setdiff1d(np.arange(m.nv),blocked)
    joints=[m.joint(i) for i in range(m.njnt) if m.jnt_limited[i] and m.jnt_dofadr[i] in dofs]
    original=[]
    for q in states:
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        original.append((d.xpos[ids].copy(),d.subtree_com[ids[0],:2].copy(),
                         d.xmat[feet].reshape(2,3,3).copy(),d.xmat[ids[0]].reshape(3,3).copy()))
    poses=states.copy()
    shoe=np.zeros((3,3))  # Horizontal position and yaw. The swing shoe may land at a new location.
    swing_z=np.array([s[0][7+swing,2] for s in original])
    peak=swing_z.argmax()
    jac=np.empty((len(ids),3,m.nv))
    jr=np.empty((2,3,m.nv))
    jc=np.empty((3,m.nv))
    jp=np.empty((3,m.nv))
    prior=np.tile([2.,2.,.25],3)**2
    vertical=np.array([0.,0.,1.])
    for _ in range(18):
        normal=np.diag(prior)
        right=-prior*shoe.ravel()
        local=[]
        for i,q in enumerate(poses):
            initial,com,rotations,hip=original[i]
            fidx=np.zeros(2,dtype=int)
            fidx[swing]=1 if i<=peak else 2
            # Native loaded contacts stay anchored, with a smooth release while the free foot lifts.
            base=swing_z[0 if i<=peak else -1]
            stance=np.ones(2)
            stance[swing]=1. if loads[i,swing]>1 else np.clip(1.-(swing_z[i]-base)/.03,0,1)
            d.qpos[:]=q
            mj.mj_fwdPosition(m,d)
            for j,body in enumerate(ids):
                mj.mj_jacBody(m,d,jac[j],jr[j-7] if j in (7,8) else None,body)
            mj.mj_jacSubtreeCom(m,d,jc,ids[0])
            mj.mj_jacBody(m,d,None,jp,ids[0])
            residual=initial+gain*(target[i]-initial)-d.xpos[ids]
            w=np.clip(np.linalg.norm(residual,axis=1)/.003,1.,7.)
            fp=stance[:,None]*[24.,24.,60.]
            fr=.15+5*stance
            foot_goal=initial[[7,8]].copy()
            foot_goal[:,:2]+=shoe[fidx,:2]
            desired=Rotation.from_rotvec(shoe[fidx,2,None]*vertical)*Rotation.from_matrix(rotations)
            rot_err=(desired*Rotation.from_matrix(d.xmat[feet].reshape(2,3,3)).inv()).as_rotvec()
            hip_goal=Rotation.from_matrix(hip)
            hip_w=.35
            if tilt_limit is not None and stance[swing]<.5:
                up=hip[:,2]
                limit=np.arccos(np.clip(up[2],-1,1))-np.deg2rad(tilt_limit)
                if limit>0:
                    axis=np.cross(up,vertical)
                    hip_goal=Rotation.from_rotvec(axis*limit/np.linalg.norm(axis))*hip_goal
                    hip_w=1.5
            hip_err=(hip_goal*Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3)).inv()).as_rotvec()
            mass=com+.5*gain*(target[i,0,:2]-initial[0,:2])
            a=np.vstack(((jac*w[:,None,None]).reshape(-1,m.nv),(fp[:,:,None]*jac[[7,8]]).reshape(6,m.nv),
                         (fr[:,None,None]*jr).reshape(6,m.nv),12*jc[:2],hip_w*jp))[:,dofs]
            b=np.r_[(residual*w[:,None]).ravel(),(fp*(foot_goal-d.xpos[feet])).ravel(),(fr[:,None]*rot_err).ravel(),
                    12*(mass-d.subtree_com[ids[0],:2]),hip_w*hip_err]
            shared=np.zeros((len(b),9))
            for side,phase in enumerate(fidx):
                k=3*phase
                row=3*len(ids)+3*side
                shared[row,k]=-fp[side,0]
                shared[row+1,k+1]=-fp[side,1]
                shared[row+8,k+2]=-fr[side]
            cross=a.T@shared
            solved=np.linalg.solve(a.T@a+.02*np.eye(len(dofs)),np.column_stack((a.T@b,cross)))
            local.append(solved)
            normal+=shared.T@shared-cross.T@solved[:,1:]
            right+=shared.T@b-cross.T@solved[:,0]
        change=np.linalg.solve(normal,right).reshape(3,3)
        new=np.clip(shoe+change,[-.025,-.025,-.12],[.025,.025,.12])
        change=(new-shoe).ravel()
        steps=np.array([sol[:,0]-sol[:,1:]@change for sol in local])
        scale=min(1.,.035/max(abs(steps).max(),1e-9))
        shoe+=scale*change.reshape(3,3)
        for i,q in enumerate(poses):
            delta=np.zeros(m.nv)
            delta[dofs]=steps[i]
            mj.mj_integratePos(m,q,delta,scale)
            enforce_ranges(m,q,joints)
    delta=np.empty((len(poses),m.nv))
    for i,q in enumerate(poses):
        mj.mj_differentiatePos(m,delta[i],1.,states[i],q)
    return gaussian_filter1d(delta,.75,axis=0,mode='nearest'),shoe
