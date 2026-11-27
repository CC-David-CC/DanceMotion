"""Fit a torso-relative 2D shoulder correction for each side of the oblique view."""
import numpy as np
from correct import bank, here, read


def features(person, side):
    points = np.asarray(person['points'])
    i = int(side=='right')
    ids = [5+i,6-i,7+i,9+i,11+i,12-i]
    if min(person['scores'][k] for k in ids)<.2:
        return None
    shoulder, opposite, elbow, wrist, hip, far_hip = points[ids]
    torso = (shoulder+opposite-hip-far_hip)/2
    scale = np.linalg.norm(torso)
    if scale<2:
        return None
    offsets = np.stack([torso,shoulder-opposite,elbow-shoulder,wrist-shoulder,hip-far_hip])/scale
    return np.r_[1.,offsets.ravel()],scale


def correct_oblique(pose, people, side, weights):
    if len(people)!=1:
        return pose
    values=features(people[0],side)
    if values is None:
        return pose
    x,scale=values
    key=side+'_shoulder'
    if key not in pose:
        return pose
    return {**pose,key:(pose[key]+scale*(x@weights[int(side=='right')])).tolist()}


if __name__=='__main__':
    splits=read(here/'expanded/fit.json')['splits']
    samples=[[],[]]
    for folder in [bank,bank/'raise-training-expansion']:
        people={r['case']:r['poses'] for r in read(folder/'vitpose-native.json')['rows']}
        for key,frame in read(folder/'images.json').items():
            name=frame['clip']
            if frame['view']!='orbit' or splits.get(name)!='train' or len(people[key])!=1:
                continue
            person=people[key][0]
            target=np.load(folder/name/'capture/orbit-targets.npy')[frame['tick'],0]
            for i,side in enumerate(('left','right')):
                values=features(person,side)
                if values is not None:
                    x,scale=values
                    samples[i].append((x,(target[16+i]-person['points'][5+i])/scale))
    weights=[]
    for data in samples:
        x,y=map(np.array,zip(*data))
        w=np.zeros((x.shape[1],2))
        for _ in range(20):
            residual=np.linalg.norm(x@w-y,axis=1)
            factor=np.sqrt(np.minimum(1.,.05/np.maximum(residual,1e-8)))
            design=x*factor[:,None]
            w=np.linalg.solve(design.T@design+np.eye(x.shape[1]),design.T@(y*factor[:,None]))
        weights.append(w)
    counts=list(map(len,samples))
    np.savez(here/'oblique-shoulder.npz',weights=weights,observations=counts)
    print(counts)
