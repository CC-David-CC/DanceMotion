"""Differentiable lower-body subset of the DanceCoach fixed-length rig registration."""
import torch
import torch.nn.functional as F


def registered_legs(x, rest, stature):
    """Input coordinates in the initial right/forward/up frame, ordered as SMPL-X 22."""
    side=F.normalize(x[...,2,:]-x[...,1,:],dim=-1)
    forward=F.normalize(torch.cross(x[...,3,:]-x[...,0,:],side,dim=-1),dim=-1)
    frame=torch.stack([side,forward,torch.cross(side,forward,dim=-1)],dim=-1)
    pelvis=x[...,0,:]*stature
    hips=pelvis[...,None,:]+(rest[[1,2]]-rest[0])@frame.transpose(-2,-1)
    chain=[hips]
    for a,b in (([1,2],[4,5]),([4,5],[7,8]),([7,8],[10,11])):
        directions=F.normalize(x[...,b,:]-x[...,a,:],dim=-1)
        lengths=(rest[b]-rest[a]).norm(dim=-1)[:,None]
        chain.append(chain[-1]+directions*lengths)
    return torch.cat([pelvis[...,None,:],*chain],dim=-2)


def stature_ratio(x,rest):
    lengths=(rest[[4,7,5,8]]-rest[[1,4,2,5]]).norm(dim=-1)
    source=(x[[4,7,5,8]]-x[[1,4,2,5]]).norm(dim=-1)
    return lengths.sum()/source.sum()
