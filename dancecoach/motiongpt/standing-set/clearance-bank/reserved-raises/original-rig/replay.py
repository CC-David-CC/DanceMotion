"""Display the same performed arm and instant through both camera layouts."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
records=read(here.parents[1]/"elbow-model/wrist-gate-frozen.json")
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",17)
dest=here.parents[4]/"site/10/wrist-track/elbow-camera-layout.mp4"
cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","800x700","-r","4","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",dest]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for run in read(here.parent/"results.json"):
        if not run["qualified"]:continue
        clip=f"reserved-{run['seed']}"
        side=int(run["side"]=="right")
        for tick in range(12):
            frame=Image.new("RGB",(800,700))
            caption=ImageDraw.Draw(frame)
            for n,(root,dataset) in enumerate([(here,"original-layout"),(here.parent,"shifted-layout")]):
                cap=root/clip/"capture"
                r=next(r for r in records if (r["clip"],r["side"],r["dataset"],r["tick"])==(clip,side,dataset,tick))
                with np.load(cap/"mesh.npz") as m: truth=m["xyz"][tick,0,18+side]
                shots=read(cap/"scene.json")["shots"]
                for v,view in enumerate(["front","orbit"]):
                    shot=next(s for s in shots if s["tick"]==tick and s["view"]==view)
                    cam=np.array(shot["K"])@np.array(shot["world_to_camera_cv"])[:3]
                    with Image.open(cap/view/f"{tick:04d}.png") as src:tile=src.convert("RGB")
                    draw=ImageDraw.Draw(tile)
                    for point,color,radius in ((truth,"cyan",9),(r["corrected"],"yellow",5)):
                        if point is None:continue
                        q=cam@np.r_[point,1.]
                        x,y=q[:2]/q[2]
                        draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=3)
                    frame.paste(tile.resize((400,300)),(400*v,335*n+32))
                err="unavailable" if r["corrected"] is None else f"{100*np.linalg.norm(r['corrected']-truth):.0f} cm"
                caption.text((8,335*n+5),f"{dataset.replace('-',' ').capitalize()} · {run['side']} elbow · {shot['time_s']:.2f} s · 3D error {err}",font=font)
            caption.text((8,676),"Cyan: simulated elbow     Yellow: estimate after the wrist-height rule",font=font)
            enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError("Video encoding failed")
