"""Learn metric joint depths from normalized image rays, camera height and gravity direction."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=261127
STEPS=1800
BATCH=256


def network():
    return nn.Sequential(nn.Linear(48,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,192),
                         nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,22))


def features(rays,height,up):
    return torch.cat((rays.flatten(1),height[:,None],up),dim=1)


def train(archives,output):
    torch.manual_seed(SEED)
    poses=[]
    groups=[]
    for path in archives:
        with np.load(path) as f:
            poses.append(f["xyz"])
            groups.append(str(f["group"]))
    assert len(groups)==len(set(groups))
    xyz=torch.tensor(np.concatenate(poses),dtype=torch.float32,device="cuda")
    model=network().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    for _ in range(STEPS):
        def rand(lo,hi):
            return torch.empty(BATCH,device="cuda").uniform_(lo,hi)
        pose=xyz[torch.randint(len(xyz),(BATCH,),device="cuda")]
        theta=rand(-np.pi,np.pi)
        radius=rand(2.2,5.8)
        height=rand(.38,2.8)
        origin=torch.stack((radius*theta.cos(),radius*theta.sin(),height),1)
        target=torch.stack((rand(-.45,.45),rand(-.45,.45),rand(.75,1.3)),1)
        forward=F.normalize(target-origin,dim=1)
        right=F.normalize(torch.stack((forward[:,1],-forward[:,0],torch.zeros_like(height)),1),dim=1)
        down=torch.linalg.cross(forward,right)
        rotation=torch.stack((right,down,forward),dim=1)
        camera=(pose-origin[:,None]) @ rotation.transpose(1,2)
        depth=camera[:,:,2]
        rays=camera[:,:,:2]/depth[:,:,None]
        rays+=torch.randn_like(rays)*rand(.002,.018)[:,None,None]
        # Simulate paired-joint confusion and heavy-tailed individual localization errors.
        for left,right_index in ((7,8),(10,11),(18,19),(20,21)):
            swap=rand(0,1)<.12
            rays[swap,left],rays[swap,right_index]=rays[swap,right_index].clone(),rays[swap,left].clone()
        rays+=torch.randn_like(rays)*.07*(torch.rand(BATCH,22,1,device="cuda")<.08)
        predicted=model(features(rays,height,rotation[:,:,2]))
        loss=F.smooth_l1_loss(predicted,depth,beta=.08)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(state=model.state_dict(),groups=groups,seed=SEED,updates=STEPS,batch=BATCH),output)


def infer(path,weights,output):
    bundle=torch.load(weights,map_location="cpu",weights_only=True)
    model=network()
    model.load_state_dict(bundle["state"])
    model.eval()
    with np.load(path) as f:
        assert set(f.files)=={"camera","cv","group"} and str(f["group"]) not in bundle["groups"]
        pred,cv=f["camera"],f["cv"]
    rotation=cv[...,:3]
    height=-np.einsum("...a,...a->...",rotation[...,2],cv[...,3])
    geom=features(torch.Tensor(pred[...,:2].reshape(-1,22,2)),torch.Tensor(height.ravel()),
                  torch.Tensor(rotation[...,2].reshape(-1,3)))
    with torch.no_grad():
        depth=model(geom).numpy().reshape(pred.shape[:-1])
    assert (depth>0).all() and np.isfinite(depth).all()
    pred[...,2]=depth
    np.save(output,pred)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","infer"])
    parser.add_argument("weights",type=Path)
    parser.add_argument("paths",type=Path,nargs="+")
    a=parser.parse_args()
    if a.mode=="train":
        train(a.paths,a.weights)
    else:
        infer(a.paths[0],a.weights,a.paths[1])
