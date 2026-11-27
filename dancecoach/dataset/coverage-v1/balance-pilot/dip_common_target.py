"""Test whether one free joint sequence can geometrically describe three measured executions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dip_rig_guidance import register


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit(goals,source,out,iterations,start=None):
    with np.load(goals) as z:
        target,rest,head,neutral=[torch.as_tensor(z[k],device='cuda',dtype=torch.float64) for k in ('goal','rest','head','neutral')]
        names=z['builds'].tolist()
    with np.load(source) as z:
        original=torch.as_tensor(z['positions_y_up'],dtype=torch.float64,device='cuda').unsqueeze(0)
    assert target.shape==(3,original.shape[1],20,3)
    params=torch.nn.Parameter(torch.zeros_like(original))
    if start is not None:
        with np.load(start) as z,torch.no_grad():
            params.copy_(torch.as_tensor(z['positions_y_up'],device='cuda')-original)
    optimizer=torch.optim.Adam([params],lr=.001)
    best=None
    def errors():
        poses=original+params
        world=torch.stack([register(poses,r,neutral,h)[0] for r,h in zip(rest,head,strict=True)])
        return (1000*(world-target)).square().sum(-1)
    for i in range(iterations+1):
        error=errors()
        peak=float(error.detach().max().sqrt())
        if i==0:
            initial=error.detach().amax(dim=(1,2)).sqrt().cpu().tolist()
        if best is None or peak<best[0]:
            best=(peak,i,(original+params).detach().cpu().numpy()[0],error.detach().amax(dim=(1,2)).sqrt().cpu().tolist())
        if i==iterations:
            break
        # Give each time sample a vote, then emphasize the globally worst endpoints.
        per_time=error.permute(1,0,2).flatten(1)
        loss=error.mean()+2*per_time.topk(4,dim=1).values.mean()+4*error.flatten().topk(24).values.mean()
        loss+=.002*(1000*params).square().mean()
        optimizer.param_groups[0]['lr']=.00001+.00099*(1-i/iterations)**2
        optimizer.zero_grad()
        if start is not None:
            # Smooth maximum over every rig, joint and time. Lower the temperature to resolve the peak.
            rms=error.clamp_min(1e-12).sqrt()
            temperature=.02+.35*(1-i/iterations)**2
            loss=temperature*torch.logsumexp(rms.flatten()/temperature,dim=0)
            optimizer.param_groups[0]['lr']=.0000003+.00009*(1-i/iterations)**2
        loss.backward()
        optimizer.step()
    assert best[0]<=max(initial)
    out.mkdir(exist_ok=True)
    path=out/'geometric-target.npz'
    np.savez_compressed(path,positions_y_up=best[2],initial_peak_mm=initial,peak_mm=best[3],builds=names)
    result=dict(method='Direct coordinate fit for a geometric feasibility check on three fixed physical executions.',
                start_sha256=sha(start) if start else None,source_sha256=sha(source),goals_sha256=sha(goals),target_sha256=sha(path),builds=names,
                initial_peak_mm=initial,optimized_peak_mm=best[3],best_iteration=best[1],iterations=iterations,
                frames=original.shape[1],torch_version=str(torch.__version__),device=torch.cuda.get_device_name())
    (out/'geometric-fit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('goals',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--iterations',type=int,default=600)
    p.add_argument('--start',type=Path,help='Refine a previous geometric target with a smooth maximum over all residuals')
    a=p.parse_args()
    fit(a.goals,a.source,a.output,a.iterations,a.start)
