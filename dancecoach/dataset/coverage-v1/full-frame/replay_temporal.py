"""Show two moving camera observations and their reconstructed right-wrist location."""
import json
from itertools import combinations
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw

here=Path(__file__).resolve().parent
root=here.parent
row=next(r for r in json.loads((root/"release.json").read_text())["shards"]
         if r["split"]=="development" and r["origin"]=="matched_camera" and r["skill"]=="right-wave")
folder=(root.parent/row["packed"]).parent
out=here/"continuous"
with np.load(folder/"training.npz") as f:
    cameras=f["cameras"].tolist()
    ids=[cameras.index(c) for c in ("MobileA","MobileB")]
    pair=list(combinations(range(4),2)).index(tuple(ids))
    room=f["rooms"].tolist().index("rehearsal")
    p=(f["K"]@f["cv"])[room,:,ids].transpose(1,0,2,3)
    truth=f["xyz"][:,21]
    time=f["time_s"]
points=np.load(out/"predictions"/(row["shard"]+"-50hz.npy"))[pair,room,:,1]
assert len(points)==len(time)
def project(world,frame):
    v=p[frame]@np.r_[world,1.]
    return v[:,:2]/v[:,2:]
cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","768x320","-r","50","-i","-",
     "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"wave-two-moving-views.mp4")]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for t,point in enumerate(points):
    image=Image.new("RGB",(768,320),(20,24,28))
    true_uv=project(truth[t],t)
    pred_uv=project(point,t)
    for c,cam in enumerate(ids):
        with Image.open(folder/"rehearsal"/"50hz"/cameras[cam]/f"{t:04}.png") as original:
            panel=original.convert("RGB")
        draw=ImageDraw.Draw(panel)
        x,y=true_uv[c]
        draw.ellipse((x-5,y-5,x+5,y+5),outline="cyan",width=2)
        x,y=pred_uv[c]
        if np.isfinite([x,y]).all() and -10<x<394 and -10<y<298:
            draw.line((x-5,y,x+5,y),fill="yellow",width=2)
            draw.line((x,y-5,x,y+5),fill="yellow",width=2)
        image.paste(panel,(c*384,0))
    error=100*np.linalg.norm(point-truth[t])
    ImageDraw.Draw(image).text((8,296),f"MobileA / MobileB    {time[t]:.2f} s    right wrist    cyan: reference    yellow: recovered    3D error: {error:.1f} cm",fill="white")
    proc.stdin.write(image.tobytes())
proc.stdin.close()
if proc.wait():raise RuntimeError("Video encoding failed")
