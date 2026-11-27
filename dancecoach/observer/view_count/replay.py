"""Render both models' fixed+moving fused wrist on the held-out studio pair."""
from pathlib import Path
import subprocess
import argparse
import numpy as np
from PIL import Image, ImageDraw
from score import fuse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
parser.add_argument("room", type=Path)
parser.add_argument("--raise-side", choices=("left","right"))
args = parser.parse_args()
folder, room = args.folder, args.room
archive = folder/"held-out.npz"
joint = 21
files = [folder/"weights"/f"predicted-camera-{n}.npy" for n in (2,4)]
legend = "Yellow cross: two-view training    Pink square: four-view training"
output = folder/"held-out-pair.mp4"
if args.raise_side:
    side = args.raise_side
    if side == "left":
        archive = room.parent/"packed.npz"
        joint = 20
    files = [folder/"both-raises"/branch/f"{side}.npy" for branch in ("baseline","mixed")]
    if side == "right":
        files[0] = folder/"paired/weights/predicted-camera-4.npy"
    legend = "Yellow cross: right-only training    Pink square: left and right training"
    output = folder/"both-raises"/f"{side}-pair.mp4"
with np.load(archive) as f:
    cv, k = f["cv"][0,:,:2], f["K"][0,:,:2]
    tracks = [f["xyz"][:,joint]]
for filename in files:
    camera = np.load(filename)[0:1,:,:2]
    tracks.append(fuse(camera,cv[None])[0,:,joint])
with subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","768x316",
                       "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                       output],stdin=subprocess.PIPE) as writer:
    for tick in range(len(cv)):
        frame = Image.new("RGB",(768,316))
        for i,name in enumerate(("Fixed","Moving")):
            with Image.open(room/"50hz"/name/f"{tick:04d}.png") as im:
                frame.paste(im,(384*i,0))
            draw = ImageDraw.Draw(frame)
            for j, (pose, color) in enumerate(zip(tracks,("cyan","yellow","magenta"))):
                proj = k[tick,i] @ (cv[tick,i] @ np.r_[pose[tick],1])
                x,y = proj[:2]/proj[2]
                x += 384*i
                if j == 0:
                    draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
                elif j == 1:
                    draw.line((x-5,y,x+5,y),fill=color,width=2)
                    draw.line((x,y-5,x,y+5),fill=color,width=2)
                else:
                    draw.rectangle((x-4,y-4,x+4,y+4),outline=color,width=2)
        draw.text((8,295),"Fixed + moving cameras    Cyan ring: realized wrist    " + legend,fill="white")
        writer.stdin.write(frame.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("Video encoding failed")
