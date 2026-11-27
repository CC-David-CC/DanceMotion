"""Supervise image-plane heatmaps for the 22 synthetic landmark slots."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HEIGHT, WIDTH = 48, 64
STEPS, BATCH, SEED = 1200, 32, 261126


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = block(3,16)
        self.mid = block(16,32)
        self.deep = block(32,48)
        self.context = block(48,64)
        self.combine = block(16+32+48+64,32)
        self.output = nn.Conv2d(32,22,1)

    def forward(self,x):
        a = self.local(x)
        b = self.mid(F.avg_pool2d(a,2))
        c = self.deep(F.avg_pool2d(b,2))
        d = self.context(F.avg_pool2d(c,2))
        fields = [a]+[F.interpolate(v,size=a.shape[2:],mode="bilinear",align_corners=False) for v in (b,c,d)]
        return self.output(self.combine(torch.cat(fields,dim=1)))


def fit(files,output,device,mirror=False):
    torch.manual_seed(SEED)
    images,targets,groups = [],[],[]
    for path in files:
        with np.load(path) as f:
            cv = f["cv"]
            camera = np.einsum("rtcab,tjb->rtcja",cv[...,:3],f["xyz"]) + cv[...,3][...,None,:]
            pix = np.einsum("rtcab,rtcjb->rtcja",f["K"],camera)
            # Blender continuous raster coordinates -> grid_sample coordinates with align_corners=False.
            uv = pix[...,:2]/pix[...,2:]
            targets.append((2*uv/np.array([384,288])-1).reshape(-1,22,2))
            images.append(f["rgb"].reshape(-1,HEIGHT,WIDTH,3))
            groups.append(str(f["group"]))
    assert len(set(groups)) == len(groups)
    fit_arrays(np.concatenate(images), np.concatenate(targets), groups, output, device, mirror)


def fit_arrays(images, targets, groups, output, device, mirror=False, supervision=None):
    """Fit RGB heatmaps to labels in normalized edge-origin coordinates."""
    torch.manual_seed(SEED)
    images = torch.from_numpy(images).permute(0,3,1,2).to(device)
    targets = torch.as_tensor(targets,dtype=torch.float32,device=device)
    if supervision is not None:
        supervision = torch.as_tensor(supervision, dtype=torch.bool, device=device)
    centers = torch.stack(torch.meshgrid(torch.arange(HEIGHT,device=device)+.5,
                                         torch.arange(WIDTH,device=device)+.5,indexing="ij")[::-1],dim=-1)
    scale_xy = torch.tensor([WIDTH,HEIGHT],device=device)
    model = Detector().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(STEPS):
        ix = torch.randint(len(images),(BATCH,),device=device)
        x = images[ix].float()/255
        joints = targets[ix]
        usable = None if supervision is None else supervision[ix]
        if mirror:
            # Mirror the virtual dancer and camera together. Swap all paired anatomical slots.
            flip = torch.rand(BATCH,device=device)<.5
            x[flip] = x[flip].flip(-1)
            order = [0,2,1,3,5,4,6,8,7,9,11,10,12,14,13,15,17,16,19,18,21,20]
            if usable is not None:
                usable[flip] = usable[flip][:,order]
            reflected = joints[flip][:,order].clone()
            reflected[...,0].neg_()
            joints[flip] = reflected
        angle = (torch.rand(BATCH,device=device)-.5)*.32
        scale = .78+torch.rand(BATCH,device=device)*.5
        cs,sn = angle.cos()*scale,angle.sin()*scale
        linear = torch.stack([cs,-sn,sn,cs],1).reshape(-1,2,2)
        shift = (torch.rand(BATCH,2,1,device=device)-.5)*.36
        grid = F.affine_grid(torch.cat([linear,shift],2),x.shape,align_corners=False)
        x = F.grid_sample(x,grid,padding_mode="border",align_corners=False)
        xy = torch.linalg.solve(linear,joints.transpose(1,2)-shift).transpose(1,2)
        xy = (xy+1)*scale_xy/2
        valid = ((xy>=0)&(xy<scale_xy)).all(-1)
        if usable is not None:
            valid = valid & usable
        delta = centers[None,None]-xy[:,:,None,None]
        target = (-delta.square().sum(-1)/2).flatten(2).softmax(-1)
        logits = model(x).flatten(2)
        per_joint = -(target*logits.log_softmax(-1)).sum(-1)
        loss = per_joint[valid].sum() / valid.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(state=model.state_dict(),train_groups=groups,seed=SEED,steps=STEPS,batch=BATCH,mirror=mirror,visibility_supervised=supervision is not None),output)


def decode_pixels(logits):
    """Soft centroid around each peak in packed 64x48 RGB coordinates."""
    top = logits.flatten(2).argmax(-1)
    cx,cy = top%WIDTH,top//WIDTH
    yy,xx = torch.meshgrid(torch.arange(HEIGHT,device=logits.device),torch.arange(WIDTH,device=logits.device),indexing="ij")
    near = ((xx-cx[...,None,None]).abs()<=2)&((yy-cy[...,None,None]).abs()<=2)
    prob = logits.masked_fill(~near,-torch.inf).flatten(2).softmax(-1).reshape_as(logits)
    return torch.stack([(prob*(xx+.5)).sum((-1,-2)),(prob*(yy+.5)).sum((-1,-2))],-1)


@torch.no_grad()
def infer(path,weights,out,device,training_features=False):
    bundle = torch.load(weights,map_location=device,weights_only=True)
    model = Detector().to(device)
    model.load_state_dict(bundle["state"])
    model.eval()
    with np.load(path) as f:
        group = str(f["group"])
        if training_features:
            assert group in bundle["train_groups"]
        else:
            assert set(f.files)=={"layout","group","rgb"} and group not in bundle["train_groups"]
        rgb = f["rgb"]
        layout = rgb.shape[:3]
        pixels = torch.from_numpy(rgb.reshape(-1,HEIGHT,WIDTH,3)).permute(0,3,1,2)
    results = []
    for x in pixels.split(32):
        logits = model(x.to(device).float()/255)
        results.append((6*decode_pixels(logits)).cpu().numpy())
    np.save(out,np.concatenate(results).reshape(*layout,22,2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","infer","training-features"))
    p.add_argument("weights",type=Path)
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--mirror",action="store_true")
    args = p.parse_args()
    if args.mode=="train":
        fit(args.paths,args.weights,"cuda",args.mirror)
    else:
        if len(args.paths) != 2:
            p.error("Inference requires an RGB archive and an output NPY file")
        infer(args.paths[0],args.weights,args.paths[1],"cuda",args.mode=="training-features")
