"""Extract frozen metric-depth predictions on training takes for downstream timing calibration."""
from pathlib import Path
import argparse
import numpy as np
import torch
from project_depth import network, features

p=argparse.ArgumentParser()
p.add_argument("weights",type=Path)
p.add_argument("archive",type=Path)
p.add_argument("pixels",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
bundle=torch.load(args.weights,map_location="cpu",weights_only=True)
model=network()
model.load_state_dict(bundle["state"])
model.eval()
with np.load(args.archive) as f:
    assert str(f["group"]) in bundle["groups"]
    K,cv=f["K"],f["cv"]
pixels=np.load(args.pixels)
homo=np.concatenate((pixels,np.ones_like(pixels[...,:1])),axis=-1)
r=np.linalg.solve(K[...,None,:,:],homo[...,None])[...,0]
rotation=cv[...,:3]
height=-np.einsum("...a,...a->...",rotation[...,2],cv[...,3])
x=features(torch.Tensor(r[...,:2].reshape(-1,22,2)),torch.Tensor(height.ravel()),torch.Tensor(rotation[...,2].reshape(-1,3)))
with torch.no_grad():
    depth=model(x).numpy().reshape(pixels.shape[:-1])
np.save(args.output,depth)
