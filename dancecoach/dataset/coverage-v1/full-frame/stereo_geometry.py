import numpy as np

def hypotheses(cameras,a,b):
    samples=np.stack(np.broadcast_arrays(a[..., :,None,:],b[...,None,:,:]),axis=-2)
    # Axes: room, tick, hand, left mode, right mode, camera, coordinates.
    p=cameras[:,:,None,None,None]
    system=samples[...,:2,None]*p[...,2:3,:]-p[...,:2,:]
    _,_,vh=np.linalg.svd(system.reshape(*system.shape[:-3],4,4))
    xyz=vh[...,-1,:]
    xyz=xyz/np.where(abs(xyz[...,3:])>1e-10,xyz[...,3:],np.nan)
    projected=(p@xyz[...,None,:,None])[...,0]
    uv=projected[...,:2]/projected[...,2:]
    error=np.square(uv-samples[...,:2]).sum(axis=(-1,-2))
    # Gaussian pixel error with sigma half a heatmap cell, equal weight per camera.
    cost=error/18-samples[...,2].sum(axis=-1)
    cost=np.where((projected[...,2]>0).all(-1)&np.isfinite(cost),cost,np.inf)
    flat=cost.reshape(*cost.shape[:-2],-1)
    points=xyz[...,:3].reshape(*flat.shape[:-1],-1,3)
    return points,flat


def recover(cameras,a,b):
    points,flat=hypotheses(cameras,a,b)
    index=flat.argmin(-1)
    selected=np.take_along_axis(points,index[...,None,None],axis=-2)[...,0,:]
    return np.where(np.isfinite(flat.min(-1)[...,None]),selected,np.nan)

