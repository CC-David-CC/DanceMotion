"""Show the RGB detector's wrist localization in every view of the reserved wave."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
root=here.parents[2]/"dataset/planted-capture"
row=next(r for r in json.loads((root/"dataset.json").read_text())["rows"]
         if r["split"]=="held_out" and r["skill"]=="right-wave")
with np.load(root/row["packed"]) as f:
    images=f["rgb"][0]
    truth=f["joints_rgb_px"][0,:,:,21]
    names=f["cameras"].tolist()
estimate=np.load(here/"heatmaps"/row["group"]/"pixels.npy")[0,:,:,21]/6
font=ImageFont.load_default(size=16)
encoder=subprocess.Popen(["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
    "-s","640x540","-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
    str(here/"held-out-wave.mp4")],stdin=subprocess.PIPE)
for i,views in enumerate(images):
    frame=Image.new("RGB",(640,540),"#18232a")
    draw=ImageDraw.Draw(frame)
    draw.text((10,5),f"Held-out right wave   {i/50:.2f} s",font=font)
    draw.text((10,27),"Right wrist     Yellow cross: RGB estimate     Cyan ring: MuJoCo",font=font)
    for c,rgb in enumerate(views):
        x0,y0=(c%2)*320,56+(c//2)*240
        frame.paste(Image.fromarray(rgb).resize((320,240),Image.Resampling.BILINEAR),(x0,y0))
        draw.text((x0+5,y0+3),names[c],font=font,stroke_width=1,stroke_fill="black")
        x,y=truth[i,c]*5+[x0,y0]
        draw.ellipse((x-6,y-6,x+6,y+6),outline="#34fbfe",width=2)
        x,y=estimate[i,c]*5+[x0,y0]
        draw.line((x-5,y,x+5,y),fill="#fff540",width=2)
        draw.line((x,y-5,x,y+5),fill="#fff540",width=2)
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
if encoder.wait():raise RuntimeError("Video encoding failed")
