"""Fit arm landmarks to calibrated RGB rays using training-set segment lengths."""
import numpy as np

from score import fuse

ARM_SLOTS = [16,17,18,19,20,21]


def recover(camera_pred, cameras, lengths):
    # Retain the independent-ray solution as the starting point.
    pose = fuse(camera_pred, cameras)
    if cameras.shape[2] < 2:
        return pose
    obs = camera_pred[...,ARM_SLOTS,:]
    rotations = cameras[...,:3]
    origin = -np.einsum("...ab,...a->...b",rotations,cameras[...,3])
    camera_ray = np.concatenate([obs[...,:2],np.ones_like(obs[...,2:])],axis=-1)
    ray = np.einsum("...ab,...ja->...jb", rotations, camera_ray)
    ray /= np.linalg.norm(ray,axis=-1,keepdims=True)
    # Constrain each arm separately, in metres. Re-linearize both segment
    # lengths after every update. The shoulders also have image observations.
    for side in range(2):
        ix = np.array([side,2+side,4+side])
        x = pose[...,ARM_SLOTS,:][...,ix,:].copy()
        u = ray[...,ix,:]
        project = np.eye(3) - u[...,None]*u[...,None,:]
        anchor = x.copy()
        for _ in range(8):
            residual = (project @ (x[:,:,None]-origin[...,None,:])[...,None])[...,0]
            # Huber weighting reduces the leverage of a single bad sight line.
            weights = np.minimum(1.,.04/np.maximum(np.linalg.norm(residual,axis=-1),1e-8))
            blocks = (weights[...,None,None]*project).sum(axis=2)
            grad = (weights[...,None]*residual).sum(axis=2)+.025*(x-anchor)
            hess = np.zeros((*x.shape[:2],9,9))
            for j in range(3):
                start=3*j
                hess[...,start:start+3,start:start+3]=blocks[...,j,:,:]+.025*np.eye(3)
            for j in range(2):
                bone=x[...,j+1,:]-x[...,j,:]
                length=np.linalg.norm(bone,axis=-1,keepdims=True)
                direction=bone/np.maximum(length,1e-8)
                diff=2.*(length-lengths[j,side])*direction
                grad[...,j,:]-=diff
                grad[...,j+1,:]+=diff
                stiff=2.*direction[...,None]*direction[...,None,:]
                a,b=slice(3*j,3*j+3),slice(3*j+3,3*j+6)
                hess[...,a,a]+=stiff
                hess[...,b,b]+=stiff
                hess[...,a,b]-=stiff
                hess[...,b,a]-=stiff
            delta=np.linalg.solve(hess,grad.reshape(*grad.shape[:2],9,1)).reshape(x.shape)
            x-=delta*np.minimum(1.,.06/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-8))
        pose[...,np.array(ARM_SLOTS)[ix],:]=x
    return pose
