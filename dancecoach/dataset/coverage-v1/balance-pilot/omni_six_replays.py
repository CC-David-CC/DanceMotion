"""Render six synchronized measured trajectories and their targets with one camera and metre scale."""
import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from omni_alignment import HERE,MOTION
from omni_swing_comparison import BASE
from world_reference import PARENTS,SLOTS,calibrated_head,reference,sample

variant=BASE+"-swing1-pi6"
folder=HERE/"omni-trunk-physics"
neutral=json.loads((HERE/"omni-alignment/neutral-head.json").read_text())["neutral_ray"]
scale=127.
height,width=656,1020
font=ImageFont.truetype("DejaVuSans.ttf",16)
gold,teal="#ffca72","#57d9d1"
clips=[]
for col,build in enumerate(["small","baseline","large"]):
    suffix="" if build=="baseline" else "-mri-"+build
    for row in json.loads((folder/f"timing-{variant}{suffix}.json").read_text()):
        side=row["source"].split("/")[1].split("-")[0]
        r=int(side=="right")
        run,=row["runs"].values()
        trial=MOTION/run["trial"]
        src=HERE/row["source"]
        model=mj.MjModel.from_xml_path(str(trial/"actuated_model.xml"))
        source_t,path=reference(model,np.load(src/"motion.npz")["positions_y_up"],json.loads((src/"generation.json").read_text())["fps"])
        path[:,13]=calibrated_head(model,path,neutral)
        with np.load(trial/"motion.npz") as a:
            t=a["time_s"]
            actual=a["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
            load=a["ground_normal_N_left_right_other"]
        if clips:
            np.testing.assert_array_equal(t,clips[0][0])
        layers=[]
        for xyz in (sample(source_t,path,t),actual):
            # Fixed orthographic view yawed from the front to show forward leg reach.
            px=170+340*col+scale*(.78*xyz[:,:,0]+.6258*xyz[:,:,1])
            py=310+300*r-scale*xyz[:,:,2]
            layers.append(np.stack([px,py],axis=2).round().astype(int))
        clips.append((t,r,col,layers,load))
assert len(clips)==6
cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","25","-i","-",
     "-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"six-balances.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for k in range(0,len(clips[0][0]),2):
        frame=Image.new("RGB",(width,height),"#16212d")
        d=ImageDraw.Draw(frame)
        time=clips[0][0][k]
        d.text((10,5),"Target on rig",font=font,fill=gold)
        d.text((145,5),"Measured MuJoCo joints",font=font,fill=teal)
        d.text((400,5),f"{time:.2f} s",font=font)
        if time>source_t[-1]:
            d.text((510,5),"Source ended · holding final target",font=font)
        for t,r,c,layers,load in clips:
            x=340*c;y=300*r
            d.text((x+10,y+33),f"{['Small','Baseline','Large'][c]} · {['left','right'][r]} stance",font=font)
            d.line((x+6,y+310,x+334,y+310),fill="#8697a2")
            for layer,ink in zip(layers,[gold,teal]):
                points=layer[k].tolist()
                for j,parent in enumerate(PARENTS[1:],1):
                    d.line((tuple(points[j]),tuple(points[parent])),fill=ink,width=3)
                for px,py in points:
                    d.ellipse((px-2,py-2,px+2,py+2),fill=ink)
            feet=[name for name,n in zip(("left","right","other"),load[k]) if n>0]
            d.text((x+10,y+311),"Floor load on "+(" + ".join(feet) or "neither foot"),font=font,fill="#b8c8d0")
        p.stdin.write(frame.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("Encoding failed")
