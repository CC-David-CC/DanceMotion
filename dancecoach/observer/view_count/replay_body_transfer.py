"""Synchronized left-wrist RGB detections on three physical builds sharing one source."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

root, output = map(Path, sys.argv[1:])
panels = []
groups = set()
for folder in root.glob("standing-controller-*"):
    record = json.loads((folder / "motion-check.json").read_text())
    groups.add(record["target_sha256"])
    with np.load(folder / "packed.npz") as data:
        fixed = data["cameras"].tolist().index("Fixed")
        ticks = data["time_s"]
        world = data["xyz"][:,20]
        matrix = data["K"][0,:,fixed] @ data["cv"][0,:,fixed]
        uvz = (matrix[...,:3] @ world[...,None])[...,0] + matrix[...,3]
        target = uvz[:,:2]/uvz[:,2:]
    pixels = np.load(folder / "pixels.npy")[0,:,fixed,20]
    panels.append((record["body_scale"],folder,ticks,target,pixels))
panels.sort()
assert len(panels)==3 and len(groups)==1
for _,_,ticks,_,_ in panels:
    np.testing.assert_array_equal(ticks,panels[0][2])
with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1152x332",
                       "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                       output],stdin=subprocess.PIPE) as writer:
    for tick in range(len(panels[0][2])):
        frame=Image.new("RGB",(1152,332))
        draw=ImageDraw.Draw(frame)
        for i,(scale,folder,_,target,pixels) in enumerate(panels):
            x=i*384
            with Image.open(folder/"studio/50hz/Fixed"/f"{tick:04d}.png") as im:
                frame.paste(im.convert("RGB"),(x,0))
            u,v=target[tick]+[x,0]
            draw.ellipse((u-4,v-4,u+4,v+4),outline="cyan",width=2)
            u,v=pixels[tick]+[x,0]
            draw.line((u-4,v,u+4,v),fill="yellow",width=2)
            draw.line((u,v-4,u,v+4),fill="yellow",width=2)
            draw.text((x+4,290),f"Body scale {scale:.2f}",fill="white")
        draw.text((4,312),"Left wrist   |   Cyan ring = simulator   |   Yellow cross = frozen RGB detector",fill="white")
        writer.stdin.write(frame.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("Comparison video encoding failed")
