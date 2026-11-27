"""Inspect an identical physical left raise and camera frame with the two render skins."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent


def make(output):
    bank=HERE/"dart-basic-65-sweep-left"
    folders=[bank/series/"capture-eight-500us-mri-large" for series in ("refined-captures","rig-skin-captures")]
    with np.load(HERE.parents[2]/"fixtures/cesium-man/skin.npz") as mesh:
        head=mesh["weights"][:,mesh["names"].tolist().index("Skeleton_neck_joint_2")]>.5
    with np.load(folders[1]/"geometry.npz") as geom:
        j=geom["joint_names"].tolist().index("left_wrist")
        times=geom["time_s"]
        tick=int((geom["xyz"][:,j,2]-geom["physical_crown_z_m"]).argmax())
        wrist=geom["xyz"][tick,j]
        physical=float(wrist[2]-geom["physical_crown_z_m"][tick])
    crowns=[]
    for folder in folders:
        with np.load(folder/"geometry.npz") as geom:
            np.testing.assert_array_equal(wrist,geom["xyz"][tick,j])
            points=geom["vertices"][tick,head]
            crowns.append(points[points[:,2].argmax()])
    with np.load(folders[0]/"training.npz") as old, np.load(folders[1]/"training.npz") as fixed:
        for field in ("cv","K","xyz","time_s","rooms","cameras"):
            np.testing.assert_array_equal(old[field],fixed[field])
        candidates=[]
        for r,room in enumerate(old["rooms"].tolist()):
            for c,name in enumerate(old["cameras"].tolist()):
                points=np.array([wrist,*crowns])
                cv=old["cv"][r,tick,c]
                p=(points@cv[:,:3].T+cv[:,3])@old["K"][r,tick,c].T
                uv=p[:,:2]/p[:,2:]
                if np.all((uv>6)&(uv<[378,282])):
                    # Select a framed view where the camera also shows the change of height ordering.
                    separation=min(uv[0,1]-uv[1,1],uv[2,1]-uv[0,1])
                    candidates.append((separation,room,name,uv))
        separation,room,camera,uv=max(candidates,key=lambda row:row[0])
        assert separation>0
    canvas=Image.new("RGB",(768,398),"#162025")
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("DejaVuSans.ttf",16)
    draw.text((9,6),f"Left raise · large rig · {times[tick]:.2f} s · {room} · {camera}",font=font)
    for i,(folder,title) in enumerate(zip(folders,("Earlier skin","Registered head and hands"))):
        with Image.open(folder/room/"50hz"/camera/f"{tick:04d}.png") as pic:
            panel=pic.convert("RGB")
        pen=ImageDraw.Draw(panel)
        (x,y),(u,v)=uv[[0,i+1]]
        pen.ellipse((x-5,y-5,x+5,y+5),outline="#ffba45",width=2)
        pen.line((u-4,v,u+4,v),fill="#69f0ff",width=2)
        pen.line((u,v-4,u,v+4),fill="#69f0ff",width=2)
        canvas.paste(panel,(384*i,35))
        draw.text((384*i+9,330),title,font=font)
        height=100*(wrist[2]-crowns[i][2])
        draw.text((384*i+9,353),f"Wrist {abs(height):.1f} cm {'above' if height>=0 else 'below'} visible crown",font=font)
    draw.text((9,377),f"Ring marks wrist · Cross marks crown · MuJoCo wrist clearance {100*physical:.1f} cm",font=font)
    output.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    make(parser.parse_args().output)
