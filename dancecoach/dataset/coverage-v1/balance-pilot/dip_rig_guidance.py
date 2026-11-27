"""Differentiable version of the fixed-length DanceCoach reference for a DiP balance."""
import torch
from torch.nn.functional import normalize


SLOTS = [0,1,2,3,4,5,6,7,8,9,10,11,12,15,16,17,18,19,20,21]
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,12,9,9,14,15,16,17]


def axes(lateral, vertical):
    x=normalize(lateral,dim=-1)
    y=normalize(torch.linalg.cross(vertical,x),dim=-1)
    return torch.stack((x,y,torch.linalg.cross(x,y)),dim=-1)


def register(source, rest, neutral, head):
    """Batch × time × 22 HumanML joints to the same once-registered 20 rig landmarks."""
    up=source.new_tensor([0.,1.,0.]).expand_as(source[:,0,0])
    side=normalize((source[:,0,2]-source[:,0,1])*source.new_tensor([1.,0.,1.]),dim=-1)
    basis=torch.stack((side,torch.linalg.cross(up,side),up),dim=-1)
    aligned=source[:,:,SLOTS]@basis[:,None]
    legs=[4,7,5,8]
    parents=[PARENTS[i] for i in legs]
    scale=(rest[legs]-rest[parents]).norm(dim=-1).sum()/(aligned[:,0,legs]-aligned[:,0,parents]).norm(dim=-1).sum(-1)
    root=rest[0]+scale[:,None,None]*(aligned[:,:,0]-aligned[:,0:1,0])
    pelvis=axes(aligned[:,:,2]-aligned[:,:,1],aligned[:,:,3]-aligned[:,:,0])
    chest=axes(aligned[:,:,15]-aligned[:,:,14],aligned[:,:,12]-aligned[:,:,9])
    frames={1:pelvis,2:pelvis,3:pelvis,9:chest,12:chest,14:chest,15:chest}
    xyz=[root]
    for j,parent in enumerate(PARENTS[1:],1):
        bone=rest[j]-rest[parent]
        if j in frames:
            segment=frames[j]@bone
        else:
            segment=normalize(aligned[:,:,j]-aligned[:,:,parent],dim=-1)*bone.norm()
        xyz.append(xyz[parent]+segment)
    chest=axes(xyz[15]-xyz[14],xyz[12]-xyz[9])
    ray=normalize((chest.transpose(-2,-1)@(xyz[13]-xyz[12]).unsqueeze(-1)).squeeze(-1),dim=-1)
    cross=torch.linalg.cross(neutral.expand_as(ray),ray)
    first=torch.linalg.cross(cross,head.expand_as(ray))
    swing=head+first+torch.linalg.cross(cross,first)/(1+ray@neutral).clamp_min(1e-6).unsqueeze(-1)
    xyz[13]=xyz[12]+(chest@swing.unsqueeze(-1)).squeeze(-1)
    points=torch.stack(xyz,dim=2)
    return points+(rest[[10,11]].mean(0)-points[:,0,[10,11]].mean(1))[:,None,None]
