"""Recover world joints from synchronized 64x48 RGB and calibrated cameras."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from fit import network
from heatmap import Detector, WIDTH, HEIGHT, decode_pixels
from arm_fusion import recover


@torch.inference_mode()
def infer(archive,weights,out,device):
    baseline=torch.load(weights/"model-4.pt",map_location=device,weights_only=True)
    heat=torch.load(weights/"heatmap.pt",map_location=device,weights_only=True)
    direct=network().to(device)
    direct.load_state_dict(baseline["state"])
    detector=Detector().to(device)
    detector.load_state_dict(heat["state"])
    detector.eval()
    direct.eval()
    with np.load(archive) as f:
        if set(f.files)!={"rgb","K_rgb","cv","group","time_s","cameras","rooms"}:
            raise ValueError("Expected RGB, calibration, time and media identifiers")
        group=f["group"].item()
        if group in baseline["train_groups"] or group in heat["train_groups"]:
            raise ValueError("Evaluation input duplicates a training source")
        rgb=f["rgb"]; k=f["K_rgb"]; cv=f["cv"]; names=f["cameras"].tolist()
        times=f["time_s"]; rooms=f["rooms"]
    lengths=np.asarray(json.loads((weights/"arm-lengths.json").read_text()))
    pixels=[]; depths=[]
    for batch in torch.from_numpy(rgb.reshape(-1,HEIGHT,WIDTH,3)).split(32):
        images=batch.permute(0,3,1,2).to(device).float()/255
        depth=(direct(images)*baseline["scale"]+baseline["mean"]).reshape(-1,22,3)[...,2]
        pixels.append(decode_pixels(detector(images)).cpu().numpy())
        depths.append(depth.cpu().numpy())
    uv=np.concatenate(pixels).reshape(*rgb.shape[:3],22,2)
    z=np.concatenate(depths).reshape(*rgb.shape[:3],22,1)
    uv1=np.concatenate([uv,np.ones_like(uv[...,:1])],axis=-1)
    rays=np.linalg.solve(k[...,None,:,:],uv1[...,None])[...,0]
    pred=np.concatenate([rays[...,:2]/rays[...,2:],z],axis=-1)
    subsets=[v for n in (4,2,1) for v in combinations(range(len(names)),n)]
    poses=np.stack([recover(pred[:,:,v],cv[:,:,v],lengths) for v in subsets]).astype(np.float32)
    np.savez_compressed(out,world_m=poses,uv_rgb=uv,time_s=times,cameras=names,rooms=rooms,
                        subsets=["+".join(names[i] for i in v) for v in subsets],group=group)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("input","weights","output"): p.add_argument(key,type=Path)
    args=p.parse_args()
    infer(args.input,args.weights,args.output,"cuda" if torch.cuda.is_available() else "cpu")
