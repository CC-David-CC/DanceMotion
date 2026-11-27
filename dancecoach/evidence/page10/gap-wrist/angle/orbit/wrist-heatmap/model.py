"""Grayscale 320 px camera panel resized to 160 px. Outputs six anatomical heatmaps."""
import torch
from torch import nn
from torch.nn import functional as F

def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class ArmHeatmaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail=block(1,16,2)
        self.arm=block(16,24,2)
        self.torso=block(24,32,2)
        self.body=block(32,48,2)
        self.merge=block(120,24)
        self.out=nn.Conv2d(24,6,1)
    def forward(self,x):
        a=self.detail(x);b=self.arm(a);c=self.torso(b);d=self.body(c)
        context=[F.interpolate(level,size=a.shape[-2:],mode='bilinear',align_corners=False) for level in (b,c,d)]
        return self.out(self.merge(torch.cat([a,*context],1)))

def decode(logits):
    n,j,h,w=logits.shape
    idx=logits.flatten(2).argmax(2)
    y,x=idx//w,idx%w
    dy,dx=torch.meshgrid(torch.arange(-2,3,device=x.device),torch.arange(-2,3,device=x.device),indexing='ij')
    local_x=(x[:,:,None]+dx.flatten()).clamp(0,w-1)
    local_y=(y[:,:,None]+dy.flatten()).clamp(0,h-1)
    confidence=logits.flatten(2).gather(2,local_y*w+local_x).softmax(2)
    xy=torch.stack([(local_x*confidence).sum(2),(local_y*confidence).sum(2)],2)
    return xy*4+1.5
