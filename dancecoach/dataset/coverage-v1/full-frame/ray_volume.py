"""Fuse frozen wrist heatmaps on calibrated rays within a declared metric depth range."""
from pathlib import Path
from itertools import combinations
import numpy as np
import torch
from torch.nn.functional import grid_sample

here=Path(__file__).resolve().parent
tensor=lambda x: torch.as_tensor(x,device="cuda",dtype=torch.float32)
cams=np.load(here/"camera-arrays.npz")
K,cv=tensor(cams["K"]),tensor(cams["cv"])
maps=tensor(np.load(here/"predictions/native-fields.npy",mmap_mode="c")[:,-2:]).reshape(-1,4,2,48,64)
def mesh(*axes):
    return torch.stack(torch.meshgrid(*[tensor(a) for a in axes],indexing="ij"),-1).reshape(-1,3)
grid=mesh(np.arange(.5,64,2),np.arange(.5,48,2),np.arange(.5,9.01,.12))
offset=mesh(np.arange(-1,1.01,.25),np.arange(-1,1.01,.25),np.arange(-.12,.121,.02))
def candidate(i,a,b,hand,samples):
    ones=torch.ones_like(samples[:,:1])
    pixel=torch.cat([samples[:,:2],ones],1)
    world=((pixel@torch.linalg.inv(K[i,a]).T)*samples[:,2:] - cv[i,a,:,3])@cv[i,a,:,:3]
    scores=0
    for c in (a,b):
        h=(world@cv[i,c,:,:3].T+cv[i,c,:,3])@K[i,c].T
        xy=h[:,:2]/h[:,2:]
        scaled=xy/tensor([32,24])-1
        s=grid_sample(maps[i,c,hand][None,None],scaled.reshape(1,1,-1,2),align_corners=False).flatten()
        scores=scores+s.masked_fill((scaled.abs()>1).any(1)|(h[:,2]<=0),-torch.inf)
    idx=scores.argmax()
    return samples[idx],world[idx],scores[idx]
results=[]
for i in range(len(maps)):
    pairs=[]
    for a,b in combinations(range(4),2):
        wrists=[]
        for hand in range(2):
            candidates=[]
            for first,second in ((a,b),(b,a)):
                center,_,_=candidate(i,first,second,hand,grid)
                _,pos,weight=candidate(i,first,second,hand,center+offset)
                candidates.append((pos,weight))
            pos,weight=zip(*candidates)
            wrists.append(torch.stack(pos)[torch.stack(weight).argmax()])
        pairs.append(torch.stack(wrists))
    results.append(torch.stack(pairs))
np.save(here/"predictions/native-ray.npy",torch.stack(results).cpu().numpy())
