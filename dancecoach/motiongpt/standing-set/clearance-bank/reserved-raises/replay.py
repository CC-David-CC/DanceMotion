"""Create a time-aligned two-view replay from the evaluated RGB samples."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
def read(name):
    return json.loads((here/name).read_text())

lookup = {(v["clip"],v["view"],v["tick"]):k for k,v in read("images.json").items()}
poses = read("vitpose-predictions.json")["rows"]
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
dest = here.parents[3]/"site/10/wrist-track/reserved-raises.mp4"
cmd = ["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","960x406",
       "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",dest]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
    for row in read("results.json"):
        if not row["qualified"]:
            continue
        side = row["side"]
        clip = f"reserved-{row['seed']}"
        folder = here/clip/"capture"
        shots = json.loads((folder/"scene.json").read_text())["shots"]
        ticks = [s["source_tick"] for s in shots if s["view"]=="front"]
        for i, tick in enumerate(ticks):
            frame = Image.new("RGB", (960,406))
            for v, view in enumerate(["front","orbit"]):
                with Image.open(folder/view/f"{i:04d}.png") as source:
                    tile = source.convert("RGB")
                draw = ImageDraw.Draw(tile)
                x,y = np.load(folder/(view+"-targets.npy"))[i,0,20+(side=="right")]
                draw.ellipse((x-6,y-6,x+6,y+6),outline="cyan",width=2)
                p = poses[lookup[clip,view,i]]
                if len(p)==1 and side+"_wrist" in p[0]:
                    x,y=p[0][side+"_wrist"]
                    draw.line((x-6,y,x+6,y),fill="yellow",width=3)
                    draw.line((x,y-6,x,y+6),fill="yellow",width=3)
                frame.paste(tile.resize((480,360)),(480*v,0))
            caption = f"{side.capitalize()} raise   |   {(tick+1)/50:.2f} s   |   Yellow cross: tracker     Cyan ring: simulated wrist"
            ImageDraw.Draw(frame).text((14,372),caption,font=font,fill="white")
            for _ in range(ticks[i+1]-tick if i+1<len(ticks) else 1):
                enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("Video encoding failed")
