"""Generate constrained T2M-GPT decoder samples from saved text-conditioned motion codes.

Optimize continuous code embeddings, leaving the decoder weights fixed. Each proposal
has one planted foot, an initial transfer, a two-second hold and a two-foot finish.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
for name in ("repo","bank","out"):
    parser.add_argument(name,type=Path)
parser.add_argument("--two-second",action="store_true")
args=parser.parse_args()
repo,bank,out=args.repo,args.bank,args.out
sys.path.insert(0,str(repo.resolve()))
if 'float' not in vars(np):
    np.float=float
from models.vqvae import HumanVQVAE
from utils.motion_process import recover_from_ric

w=repo/'weights'
cfg=SimpleNamespace(quantizer='ema_reset',mu=.99,dataname='t2m')
vq=HumanVQVAE(cfg,512,512,512,2,2,512,3,3)
vq.load_state_dict(torch.load(w/'VQVAE/net_last.pth',weights_only=True,map_location='cpu')['net'])
vq.cuda().eval().requires_grad_(False)
mean,std=[torch.from_numpy(np.load(w/'meta'/f)).float().cuda() for f in ('mean.npy','std.npy')]
rows=json.loads((bank/'screen.json').read_text())['rows']
for stance in ('left','right'):
    side=int(stance=='right')
    free=1-side
    candidates=[r for r in rows if r['absolute']['stance']==stance and r['best_two_second_lift'] and r['absolute']['frames']>=112]
    candidates.sort(key=lambda r:r['best_two_second_lift']['maximum_stance_travel_m']+r['normalized']['end_height_offset_m'])
    for r in candidates[:4]:
        src=bank/(stance+'-stance')/str(r['seed'])
        with np.load(src/'motion.npz') as f:
            idx=torch.from_numpy(f['tokens']).cuda()
            original=torch.from_numpy(f['positions_y_up']).cuda()
        init=vq.vqvae.quantizer.dequantize(idx).reshape(1,-1,512).transpose(1,2).contiguous()
        z=init.clone().requires_grad_(True)
        opt=torch.optim.Adam([z],lr=.12)
        n=len(original)
        time=torch.arange(n,device='cuda')/20
        def ramp(start,width):
            t=((time-start)/width).clamp(0,1)
            return t*t*(3-2*t)
        # The phrase calls for one balanced lift. Plan the foot and pelvis cues
        # explicitly, retaining the decoder's original pose as a soft reference.
        descent=3.45 if args.two_second else (n-1)/20-1.25
        rise=ramp(1.3,.55)-ramp(descent,.55)
        shift=ramp(.1,1.0)-ramp(descent+.60,.6)
        root=original[0,0]
        axis=(original[0,2]-original[0,1])[[0,2]]
        axis=axis/axis.norm()
        stance_sign=1 if side else -1
        anchors=original[0,[7,8,10,11]].clone()
        # Stand over the feet even if the unconditioned start resembles sitting.
        # Keep toe direction from each foot and use the source pelvis width.
        for k in (0,1):
            offset=anchors[2+k]-anchors[k]
            anchors[k,[0,2]]=root[[0,2]]+(-1 if k==0 else 1)*.115*axis
            anchors[k,1]=.08
            anchors[2+k]=anchors[k]+offset
            anchors[2+k,1]=.035
        feet=anchors[None].repeat(n,1,1)
        feet[:,[free,2+free],1]+=.10*rise[:,None]
        desired_root=root[[0,2]]+stance_sign*.07*shift[:,None]*axis
        for step in range(2001):
            raw=vq.vqvae.decoder(z).transpose(1,2)*std+mean
            xyz=recover_from_ric(raw.float(),22)[0]
            err=xyz[:,[7,8,10,11]]-feet
            if step==2000:
                break
            if step in (1300,1750):
                opt.param_groups[0]['lr'] *= .3
            stance_error=err[:,[side,2+side]]
            loss=(stance_error.square().mean()+.4*stance_error.abs().amax().square()
                  + .1*(xyz[:,0,1]-.90).square().mean()
                  + err.square().mean()+.20*err.abs().amax().square()
                  +.45*(xyz[:,0,[0,2]]-desired_root).square().mean()
                  +.015*((xyz-xyz[:,0:1])-(original-original[:,0:1])).square().mean()
                  +.0001*(z-init).square().mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
        folder=out/(stance+'-stance')/src.name
        folder.mkdir(parents=True,exist_ok=True)
        pose=xyz.detach().cpu().numpy()
        assert np.isfinite(pose).all()
        np.savez_compressed(folder/'motion.npz',positions_y_up=pose,features=raw.detach().cpu().numpy(),
                            guided_latents=z.detach().cpu().numpy(),tokens=idx.cpu().numpy())
        meta=json.loads((src/'generation.json').read_text())
        meta.update(method="T2M-GPT frozen decoder with continuous foot and pelvis constraints",
                    raw_pose_sha256=r['pose_sha256'],source_tokens_seed=r['seed'],steps=step,planned_descent_s=descent,
                    generator_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (folder/'generation.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(stance,src.name,flush=True)
