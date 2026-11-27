"""Estimate the projected rig shoulder from the visible arm and opposite shoulder."""
import numpy as np
from correct import bank, basis, here, read


def features(pose, side):
    axes = basis(pose,side)
    if axes is None:
        return None
    scale = np.linalg.norm(axes,axis=0).mean()
    return np.column_stack((axes, [0.,scale]))


def correct_arm(pose, side, weights, wrist_weights=None):
    result = dict(pose)
    x = features(pose,side)
    if x is not None:
        name = side+'_shoulder'
        result[name] = (pose[name] + x @ weights).tolist()
        if wrist_weights is not None:
            name = side+'_wrist'
            result[name] = (pose[name] + x[:,:3] @ wrist_weights).tolist()
    return result


if __name__=='__main__':
    split = read(here/'expanded/fit.json')['splits']
    x, y = [], []
    for folder in (bank,bank/'raise-training-expansion'):
        poses = read(folder/'vitpose-predictions.json')['rows']
        for key, frame in read(folder/'images.json').items():
            clip = frame['clip']
            if split.get(clip)!='train' or len(poses[key])!=1:
                continue
            pose = poses[key][0]
            targets = np.load(folder/clip/'capture'/(frame['view']+'-targets.npy'))[frame['tick'],0]
            for i,side in enumerate(('left','right')):
                design = features(pose,side)
                if design is not None:
                    x.append(design)
                    y.append(targets[16+i]-pose[side+'_shoulder'])
    x,y = np.array(x),np.array(y)
    w = np.zeros(x.shape[-1])
    for _ in range(20):
        residual = np.linalg.norm(x @ w - y,axis=1)
        factor = np.sqrt(np.minimum(1.,5/np.maximum(residual,1e-8)))
        a = (x*factor[:,None,None]).reshape(-1,len(w))
        b = (y*factor[:,None]).ravel()
        w = np.linalg.solve(a.T@a + 1000*np.eye(len(w)), a.T@b)
    np.savez(here/'shoulder.npz',weights=w,observations=len(y))
    print(len(y),w)
