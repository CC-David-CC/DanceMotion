"""Eight clean simulated cameras with the single-view wrist predictions and world-space errors."""
import sys
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw

folder, predictions, output = map(Path, sys.argv[1:])
with np.load(folder/"packed.npz") as f:
    cv, k, world = f["cv"][0], f["K"][0], f["xyz"]
    names = f["cameras"].tolist()
assert len(names) == 8
pred = np.load(predictions)[0]
with subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1024x450",
                       "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                       output],stdin=subprocess.PIPE) as writer:
    for tick, wrist in enumerate(world[:,20]):
        frame = Image.new("RGB",(1024,450))
        draw = ImageDraw.Draw(frame)
        for i,name in enumerate(names):
            x, y = (i%4)*256,(i//4)*213
            with Image.open(folder/"studio/50hz"/name/f"{tick:04d}.png") as im:
                frame.paste(im.convert("RGB").resize((256,192),Image.Resampling.LANCZOS),(x,y))
            estimate = pred[tick,i,20]
            observed = cv[tick,i] @ np.r_[wrist,1.]
            recovered = np.linalg.solve(cv[tick,i,:,:3],np.r_[estimate[:2],1]*estimate[2] - cv[tick,i,:,3])
            for measurement, marker in ((observed,"circle"),(np.r_[estimate[:2],1.],"cross")):
                proj = k[tick,i] @ measurement
                u,v = (proj[:2]/proj[2])*(256/384)
                if not (0 <= u < 256 and 0 <= v < 192):
                    continue
                u += x
                v += y
                if marker == "circle":
                    draw.ellipse((u-4,v-4,u+4,v+4),outline="cyan",width=2)
                else:
                    draw.line((u-4,v,u+4,v),fill="yellow",width=2)
                    draw.line((u,v-4,u,v+4),fill="yellow",width=2)
            error = 100*np.linalg.norm(wrist-recovered)
            draw.text((x+4,y+194),f"{name}    {error:.1f} cm",fill="white")
        draw.text((4,429),"Left wrist     Cyan ring: simulated position     Yellow cross: RGB prediction     Error: single-camera 3D distance",fill="white")
        writer.stdin.write(frame.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("Video encoding failed")
