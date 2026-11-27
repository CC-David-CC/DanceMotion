"""Full-frame release detector with a trainable subpixel input layer."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

here=Path(__file__).resolve().parent
if len(here.parents)>=3:
    sys.path.insert(0,str(here.parents[2]/"observer/view_count"))
from heatmap import Detector, decode_pixels

class FullFrame(nn.Module):
    def __init__(self, rich):
        super().__init__()
        self.detector=Detector()
        self.detail=nn.Conv2d(108,3,3,padding=1,bias=False)
        nn.init.zeros_(self.detail.weight)
        self.rich=rich

    def forward(self,x):
        small=F.avg_pool2d(x,6)
        subpixels=F.pixel_unshuffle(x,6) if self.rich else small.repeat_interleave(36,dim=1)
        return self.detector(small+self.detail(subpixels))

def train():
    imgs=torch.from_numpy(np.load(here/"train.npy")).permute(0,3,1,2).cuda()
    uv=torch.from_numpy(np.load(here/"labels.npy")).float().cuda()
    y,x=torch.meshgrid(torch.arange(48,device="cuda")+.5,torch.arange(64,device="cuda")+.5,indexing="ij")
    base=torch.load(here.parent/"development-baseline/heatmap.pt",weights_only=True)
    for rich,name in ((False,"low"),(True,"native")):
        torch.manual_seed(261134)
        net=FullFrame(rich).cuda()
        net.detector.load_state_dict(base["state"])
        opt=torch.optim.AdamW(net.parameters(),lr=.00025)
        for _ in range(1000):
            ix=torch.randint(len(imgs),(32,),device="cuda")
            rgb=imgs[ix].float()/255
            rgb=(rgb*(.7+.6*torch.rand(32,3,1,1,device="cuda"))+.12*(torch.rand(32,3,1,1,device="cuda")-.5)).clamp(0,1)
            xy=uv[ix]
            dx=x-xy[...,0,None,None]; dy=y-xy[...,1,None,None]
            soft=(-(dx.square()+dy.square())/2).flatten(2).softmax(-1)
            valid=((xy>=0)&(xy<xy.new_tensor([64,48]))).all(-1)
            loss=-(soft*net(rgb).flatten(2).log_softmax(-1)).sum(-1)[valid].mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save(net.state_dict(),here/(name+".pt"))

@torch.inference_mode()
def infer(continuous=False):
    folder=Path("/input")
    rgb=np.load(folder/"development.npy",mmap_mode="r")
    for rich,name in ((False,"low"),(True,"native")):
        if continuous and not rich:
            continue
        net=FullFrame(rich).cuda().eval()
        net.load_state_dict(torch.load(folder/(name+".pt"),weights_only=True))
        px=[]
        candidates=[]
        fields=[]
        for frames in np.array_split(rgb, (len(rgb)+31)//32 if continuous else 30):
            x=torch.from_numpy(frames.copy()).cuda().permute(0,3,1,2).float()/255
            logits=net(x)
            if not continuous and rich:
                fields.append(logits.cpu().half().numpy())
            px.append((6*decode_pixels(logits)).cpu().numpy())
            peaks=logits.masked_fill(logits!=F.max_pool2d(logits,5,1,2),-torch.inf)
            values,index=peaks[:,16:22].flatten(2).topk(6)
            offsets=torch.arange(-2,3,device=x.device)
            dy,dx=torch.meshgrid(offsets,offsets,indexing="ij")
            xx=index[...,None]%64+dx.flatten()
            yy=index[...,None]//64+dy.flatten()
            inside=(xx>=0)&(xx<64)&(yy>=0)&(yy<48)
            gather=(yy*64+xx).clamp(0,64*48-1).flatten(2)
            patch=logits[:,16:22].flatten(2).gather(2,gather).reshape_as(xx)
            prob=patch.masked_fill(~inside,-torch.inf).softmax(-1)
            candidates.append(torch.stack([6*((xx+.5)*prob).sum(-1),6*((yy+.5)*prob).sum(-1),values],-1).cpu().numpy())
        if fields:
            np.save(Path("/out")/(name+"-fields.npy"),np.concatenate(fields))
        np.save(Path("/out")/(name+".npy"),np.concatenate(px))
        np.save(Path("/out")/(name+"-modes.npy"),np.concatenate(candidates)[:,-2:])
        np.save(Path("/out")/(name+"-arms.npy"),np.concatenate(candidates))

if sys.argv[1]=="train":train()
else:infer(sys.argv[1]=="continuous")
