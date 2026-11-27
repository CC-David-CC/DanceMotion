"""Reference assignment shared by the group and paired isolation evaluations."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from pair_views import TORSO


def reference_assignment(poses, xy, names):
    torso=TORSO
    n=len(xy)
    indices=[names.index(k) for k in torso]
    anchors=xy[:,indices]
    lengths=np.linalg.norm(anchors[:,:2].mean(axis=1)-anchors[:,2:].mean(axis=1),axis=1)
    # Require three torso landmarks. A large cost prioritizes feasible match count.
    costs=np.full((len(poses),n),1e6)
    for j,pose in enumerate(poses):
        visible=[k for k in torso if k in pose]
        if len(visible)<3:continue
        distances=np.linalg.norm(xy[:,[names.index(k) for k in visible]]-[pose[k] for k in visible],axis=-1)
        error=distances.mean(axis=1)/np.maximum(1,lengths)
        costs[j]=np.where(error<=.5,error,1e6)
    det,person=linear_sum_assignment(costs)
    pairs={int(d):int(p) for d,p in zip(det,person) if costs[d,p]<1e6}
    return pairs, lengths
