"""Make a full-resolution four-camera QA sheet at the strongest cross-person obstruction."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

group=Path(sys.argv[1])
rooms=("studio","rehearsal")
candidates=[]
slots=[j for j in range(22) if j not in (13,14)]
for room in rooms:
    with np.load(group/room/"observations.npz") as f:
        mask=(f["first_surface_class"][...,slots]==3).sum(axis=(2,3))
        t=np.argmax(mask.max(1)-mask.min(1))
        candidates.append((mask[t].max()-mask[t].min(),room,t))
_,room,t=max(candidates)
with np.load(group/room/"observations.npz") as f:
    cams=f["cameras"].tolist()
    uv=f["uv_px"][t]
    cls=f["first_surface_class"][t]
    time=f["time_s"][t]
    ids=f["subjects"].tolist()
image=Image.new("RGB",(768,676),(21,28,34))
draw=ImageDraw.Draw(image)
font=ImageFont.load_default(size=15)
draw.text((10,5),f"{group.name}   {room}   {time:.2f} s",font=font)
draw.text((10,27),"Red cross = another dancer is the first surface on the ray to this joint",font=font)
for c,name in enumerate(cams):
    x,y=c%2*384,52+c//2*310
    with Image.open(group/room/"rgb"/name/f"{t:04}.png") as rgb:image.paste(rgb,(x,y))
    for p in range(len(ids)):
        for j in slots:
            if cls[c,p,j]!=3:continue
            a,b=uv[c,p,j]+[x,y]
            for sign in (-1,1):
                draw.line((a-3,b-sign*3,a+3,b+sign*3),fill="#ff5149",width=2)
    count=int((cls[c][:,slots]==3).sum())
    draw.text((x+8,y+289),f"{name}    {count} cross-person hits",font=font)
image.save(group/"occlusion-qa.jpg",quality=93)
