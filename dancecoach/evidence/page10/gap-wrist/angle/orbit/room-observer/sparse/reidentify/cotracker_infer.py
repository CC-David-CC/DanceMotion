"""Run from the staged directory on llm-60 with the pinned repository on PYTHONPATH."""
from pathlib import Path
import hashlib
import json
import argparse
import subprocess
import time
import numpy as np
from PIL import Image
import torch
from cotracker.predictor import CoTrackerPredictor

parser=argparse.ArgumentParser()
parser.add_argument("--queries",choices=["single","arm"])
mode=parser.parse_args().queries
spec=json.loads(Path('cotracker-protocol.json').read_text())
weights=Path('scaled_offline.pth')
assert hashlib.sha256(weights.read_bytes()).hexdigest()==spec['sha256']
assert subprocess.check_output(['git','-C','co-tracker','rev-parse','HEAD'],text=True).strip()==spec['revision']
model=CoTrackerPredictor(checkpoint=str(weights)).cuda().eval()
for take,anchors in json.loads(Path('anchors.json').read_text()).items():
    views={}
    for view,anchor in zip(('front','oblique'),anchors):
        paths=sorted((Path(take)/view).glob('*.jpg'),key=lambda p:int(p.stem))
        imgs=np.stack([np.asarray(Image.open(p).convert('RGB')) for p in paths])
        video=torch.from_numpy(imgs).permute(0,3,1,2)[None].cuda().float()
        points=anchor if mode=="arm" else anchor[:1] if mode=="single" else [anchor]
        query=torch.tensor([[[0.,*point] for point in points]],device='cuda')
        start=time.monotonic()
        with torch.inference_mode():
            xy,vis=model(video,queries=query)
        views[view]=dict(ticks=[int(p.stem) for p in paths],pixels=xy[0,:,0].cpu().tolist(),
                         visible=vis[0,:,0].cpu().tolist(),elapsed_s=time.monotonic()-start,
                         image_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
    suffix=f"-{mode}" if mode else ""
    Path(f'{take}{suffix}-tracks.json').write_text(json.dumps(dict(views=views,anchors=anchors,torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated()),indent=1)+'\n')
