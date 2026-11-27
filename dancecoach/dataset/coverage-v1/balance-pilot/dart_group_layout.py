"""Select a room layout for a sustained obstruction of an active wrist, then verify in Blender."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


def main():
    root=Path(__file__).resolve().parent/'dart-groups'
    source=root/'wave-raise'
    design=json.loads((source/'sources.json').read_text())
    actors=[]
    bounds=[]
    for entry in design:
        with np.load(source/entry['capture_directory']/'geometry.npz') as geo:
            actors.append(geo['xyz'][::5])
            points=geo['vertices'][::5,:, :2].reshape(-1,2)
            bounds.append(points[ConvexHull(points).vertices].astype(float))
    with np.load(source/'training.npz') as pack:
        cv=pack['cv'][:,::5]
        cameras=pack['cameras'].tolist()
        rooms=pack['rooms'].tolist()
    centers=-np.einsum('rtcij,rtci->rtcj',cv[...,:3],cv[...,3])
    # The waving right wrist is active above its elbow; the left raise above its shoulder.
    wrists=[19,18]
    above=[17,14]
    rows=[]
    for seed in range(800,1000,2):
        rng=np.random.default_rng(seed)
        angle=rng.uniform(-np.pi,np.pi)
        direction=np.array([np.cos(angle),np.sin(angle),0.])
        spacing=max(rng.uniform(.9,1.4),.05+(bounds[0]@direction[:2]).max()-(bounds[1]@direction[:2]).min())
        poses=[a+sign*.5*spacing*direction for a,sign in zip(actors,[-1,1],strict=True)]
        for i,wrist in enumerate(wrists):
            target=poses[i][:,wrist]
            active=target[:,2]>poses[i][:,above[i],2]
            # Torso, head and pelvis proxies screen the layout. Final evidence uses native mesh rays.
            other=poses[1-i]
            landmarks=other[:,[0,6,9,13]]
            ray=target[None,:,None,:]-centers
            length=np.linalg.norm(ray,axis=-1)
            ray/=length[...,None]
            vectors=landmarks[None,:,None,:,:]-centers[:,:,:,None,:]
            depth=np.einsum('rtcbj,rtcj->rtcb',vectors,ray)
            distance=np.linalg.norm(vectors-depth[...,None]*ray[:,:,:,None,:],axis=-1)
            hit=((depth>0)&(depth<length[...,None]-.1)&(distance<np.array([.12,.14,.14,.09]))).any(axis=-1)
            possible=active[None,:,None] & hit & (~hit).any(axis=-1,keepdims=True)
            for room,cam in np.argwhere(possible.sum(axis=1)>0):
                edges=np.flatnonzero(np.diff(np.r_[False,possible[room,:,cam],False]))
                longest=max(edges[1::2]-edges[::2])
                rows.append(dict(seed=seed,dancer=design[i]['skill'],room=rooms[room],camera=cameras[cam],
                                 active_samples=int(possible[room,:,cam].sum()),longest_samples=int(longest)))
    winner=max(rows,key=lambda r:(r['longest_samples'],r['active_samples'],-r['seed']))
    out=root/'active-wrist-obstruction'
    out.mkdir(exist_ok=True)
    (out/'sources.json').write_text((source/'sources.json').read_text())
    (out/'layout.json').write_text(json.dumps(dict(selection=winner,candidates=100,sample_hz=10,
                                        method='Maximum continuous active-wrist obstruction by approximate body volumes; verify native labels.'),indent=2)+'\n')
    print(winner)


if __name__=='__main__':
    main()
