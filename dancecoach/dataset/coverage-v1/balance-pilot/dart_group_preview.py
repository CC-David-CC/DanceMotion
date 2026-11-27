"""Show the measured wrist in two synchronized camera views and identify cross-person obstruction."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def preview(folder):
    chosen=json.loads((folder/"wrist-views.json").read_text())["pairs"][0]
    room=folder/chosen["room"]
    names=[chosen["blocked_view"],chosen["other_view"]]
    font=ImageFont.load_default(size=16)
    with np.load(room/"observations.npz") as obs, np.load(folder/"training.npz") as packed:
        cams=[obs["cameras"].tolist().index(name) for name in names]
        person=obs["subjects"].tolist().index(chosen["dancer"])
        joint=packed["joint_names"].tolist().index(chosen["joint"])
        coords=obs["uv_px"][:,cams,person,joint]
        labels=obs["first_surface_class"][:,cams,person,joint]
        times=obs["time_s"]
    colors=["#aaaaaa","#6be2ee","#6be2ee","#ff9d69","#e6cc7b"]
    descriptions=["out of frame or clip range","ray reaches wrist","ray hits same dancer","blocked by other dancer","blocked by room"]
    temp=folder/"wrist-evidence.partial.mp4"
    command=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","768x350","-framerate","50","-i","-",
             "-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-movflags","+faststart","-y",str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for t,seconds in enumerate(times):
            view=Image.new("RGB",(768,350),(20,25,30))
            draw=ImageDraw.Draw(view)
            draw.text((8,5),f"{chosen['dancer']}   {chosen['joint'].replace('_',' ')}   ·   simulated joint location   ·   {seconds:.2f} s",font=font)
            for j,name in enumerate(names):
                offset=384*j
                with Image.open(room/"rgb"/name/f"{t:04d}.png") as img:
                    view.paste(img,(offset,30))
                label=labels[t,j]
                if label:
                    u,v=coords[t,j]
                    draw.ellipse((u+offset-5,v+25,u+offset+5,v+35),outline=colors[label],width=2)
                draw.text((offset+7,322),f"{name}   ·   {descriptions[label]}",fill=colors[label],font=font)
            proc.stdin.write(view.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Evidence video encode failed")
    temp.replace(folder/"wrist-evidence.mp4")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    preview(parser.parse_args().scene)
