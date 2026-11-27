"""Fit equivalent wrist heatmaps and freeze predictions from blind image patches."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

def detector():
    return nn.Sequential(nn.Conv2d(3,24,5,padding=2,stride=2),nn.GroupNorm(4,24),nn.SiLU(),
                         nn.Conv2d(24,32,5,padding=2,stride=2),nn.GroupNorm(4,32),nn.SiLU(),
                         nn.Conv2d(32,32,5,padding=2),nn.GroupNorm(4,32),nn.SiLU(),
                         nn.Conv2d(32,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))

def train(folder):
    with np.load(folder/"train.npz") as f:
        target=torch.tensor(f["targets"],device="cuda",dtype=torch.float32)
        axis=torch.arange(16,device="cuda")*4+2
        xy=torch.stack(torch.meshgrid(axis,axis,indexing="ij")[::-1],-1)
        soft=(-((xy-target[:,None,None])**2).sum(-1)/32).flatten(1).softmax(1)
        for name in ("low","native"):
            torch.manual_seed(261133)
            model=detector().cuda()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            images=torch.from_numpy(f[name]).cuda().permute(0,3,1,2)
            for _ in range(650):
                ix=torch.randint(len(images),(64,),device="cuda")
                logits=model(images[ix].float()/255).flatten(1)
                loss=-(soft[ix]*logits.log_softmax(1)).sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            torch.save(model.state_dict(),folder/(name+".pt"))

@torch.inference_mode()
def infer(folder,out):
    with np.load(folder/"development.npz") as f:
        assert set(f.files)=={"low","native","origin"}
        for name in ("low","native"):
            model=detector().cuda().eval()
            model.load_state_dict(torch.load(folder/(name+".pt"),weights_only=True))
            chunks=[]
            for patch in np.array_split(f[name],32):
                logit=model(torch.from_numpy(patch).cuda().permute(0,3,1,2).float()/255).flatten(1)
                peak=logit.argmax(1)
                axis=torch.arange(16,device="cuda")
                xy=torch.stack(torch.meshgrid(axis,axis,indexing="ij")[::-1],-1).reshape(-1,2)
                center=torch.stack([peak%16,peak//16],-1)
                near=(xy[None]-center[:,None]).abs().amax(-1)<=1
                prob=logit.masked_fill(~near,-torch.inf).softmax(1)
                chunks.append((prob@(xy.float()*4+2)).cpu().numpy())
            np.save(out/(name+".npy"),f["origin"]+np.concatenate(chunks))

if sys.argv[1]=="train":train(Path(sys.argv[2]))
else:infer(Path(sys.argv[2]),Path(sys.argv[3]))
