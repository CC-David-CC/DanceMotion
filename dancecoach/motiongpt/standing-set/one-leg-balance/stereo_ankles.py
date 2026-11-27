"""Recover world-space ankles from calibrated 320-pixel camera observations."""
import numpy as np

def triangulate(points,matrices):
    if any(p is None for p in points):
        return None
    # Stored Blender camera matrices yield NDC, while observations use top-left image pixels.
    ndc=[np.array([p[0]/160-1,1-p[1]/160]) for p in points]
    equations=[xy[k]*m[3]-m[k] for m,xy in zip(matrices,ndc) for k in (0,1)]
    h=np.linalg.svd(equations)[2][-1]
    if abs(h[3])<1e-9:
        return None
    world=h/h[3]
    for m,p in zip(matrices,points):
        clip=m@world
        reproj=160*(1+clip[:2]/clip[3]*[1,-1])
        if clip[3]<=0 or np.linalg.norm(reproj-p)>6:
            return None
    return world[:3]

