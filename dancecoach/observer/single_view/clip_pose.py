"""Fit a frozen CLIP patch-feature ridge head from the left/right development clips."""
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPVisionModel

revision = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
model = CLIPVisionModel.from_pretrained('openai/clip-vit-base-patch32', revision=revision).cuda().eval()
mean = torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
std = torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]


@torch.inference_mode()
def features(clip, panel):
    vf = f'crop=320:320:{320*panel}:0,scale=224:224:flags=bicubic'
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',clip+'.mp4','-vf',vf,'-pix_fmt','rgb24','-f','rawvideo','-'])
    frames = np.frombuffer(raw,np.uint8).reshape(-1,224,224,3)
    batches = []
    for start in range(0,len(frames),32):
        pixels = torch.tensor(frames[start:start+32],device='cuda').permute(0,3,1,2).float()/255
        patches = model((pixels-mean)/std).last_hidden_state[:,1:]
        batches.append(patches.flatten(1))
    return torch.cat(batches)


x, y = [], []
for clip in ('left','right'):
    cams = json.loads(Path(clip+'.json').read_text())['views']
    for panel,cam in enumerate(('front','oblique')):
        x.append(features(clip,panel))
        y.append(torch.tensor(cams[cam]['pixels'], device='cuda')[:,[16,17,20,21]].flatten(1))
x,y = torch.cat(x),torch.cat(y)
center,intercept = x.mean(0),y.mean(0)
x -= center
gram = x @ x.T
ridge = 0.001 * gram.diag().mean()
coef = x.T @ torch.linalg.solve(gram + ridge*torch.eye(len(x),device='cuda'),y-intercept)
torch.save(dict(revision=revision,center=center.cpu(),coef=coef.cpu(),intercept=intercept.cpu(),ridge=ridge.item()),'clip-head.pt')
pred = {}
for panel,cam in enumerate(('front','oblique')):
    pred[cam] = ((features('test',panel)-center) @ coef+intercept).reshape(-1,4,2).cpu().numpy()
np.savez_compressed('clip-predictions.npz',**pred)
