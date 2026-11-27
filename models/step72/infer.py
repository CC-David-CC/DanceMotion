"""Emit one timestamped pixel-coordinate prediction per displayed RGB frame."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from dm69_model import build_model

ROOT=Path(__file__).resolve().parent


def frames(path):
    if path.suffix.lower() in ('.png','.jpg','.jpeg'):
        with Image.open(path) as image:
            yield 0.0,image.convert('RGB')
        return
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',path]))
    times=[float(f['best_effort_timestamp_time']) for f in meta['frames']]
    if not times:
        raise ValueError('No timestamped video frames')
    cmd=['ffmpeg','-v','error','-i',path,'-map','0:v:0','-fps_mode','passthrough','-f','image2pipe','-c:v','ppm','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as decoder:
        for t in times:
            stream=decoder.stdout
            if stream.readline()!=b'P6\n':
                raise ValueError('Missing decoded RGB frame')
            size=tuple(map(int,stream.readline().split()))
            if stream.readline()!=b'255\n':
                raise ValueError('Unexpected RGB bit depth')
            yield t-times[0],Image.frombytes('RGB',size,stream.read(size[0]*size[1]*3))
        if decoder.stdout.read(1) or decoder.wait():
            raise ValueError('Decoded frame inventory differs from timestamps')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--model',choices=['source','narrow','broad'],default='source')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'manifest.json').read_text())
    path=ROOT/(args.model+'.pt')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=manifest['weights'][args.model]:
        raise ValueError('Checkpoint digest mismatch')
    model=build_model()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state'])
    model.to(args.device).eval()
    with torch.inference_mode():
        for i,(seconds,frame) in enumerate(frames(args.input)):
            rgb=np.array(frame.resize((640,360),Image.Resampling.BILINEAR))
            x=torch.from_numpy(rgb).permute(2,0,1).contiguous().to(args.device,torch.float32)/255
            normalized=model(x[None])[0].double().cpu().numpy()
            xy=normalized*np.array([frame.width,frame.height*1280/720])
            print(json.dumps(dict(frame=i,time_s=seconds,size=frame.size,checkpoint=digest,
                pixel_xy=dict(zip(manifest['joints'],xy.tolist(),strict=True))),allow_nan=False))


if __name__=='__main__':
    main()
