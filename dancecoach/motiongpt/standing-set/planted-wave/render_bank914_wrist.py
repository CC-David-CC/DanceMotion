"""Project the wrist evaluated by the fallback counter onto both original camera frames."""
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_wrist_ensemble import here, observe, site

directory = here / "bank914-camera/bank914-torso"
wrists, _ = observe(directory / "background-weights")
trial, = (here.parent / "frozen-bank-02/right-wave-261125914").glob("*body1.1*")
with np.load(trial / "motion.npz") as archive:
    truth = archive["positions_y_up"][:, 21, :][:, [0, 2, 1]].copy()
    truth[:, 1] *= -1
estimate = wrists["blended"]
row = json.loads((site / "wave-bank914-camera.json").read_text())["builds"]["torso"]
cams = json.loads((here / "composed-half-speed/camera-matrices.json").read_text())
projected = {}
for view, cam in cams.items():
    m = np.array(cam["projection"]) @ cam["world_to_camera"]
    def project(points):
        clip = np.column_stack([points, np.ones(len(points))]) @ m.T
        return (clip[:, :2] / clip[:, 3:4] * [.5, -.5] + .5) * 320
    projected[view] = project(truth), project(estimate)

font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
cyan, yellow = "#42e0e5", "#ffce45"
output = site / "bank914-wrist-overlay.mp4"
command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x436",
           "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
    for tick in range(len(truth)):
        frame = Image.new("RGB", (640,436), "#15232b")
        draw = ImageDraw.Draw(frame)
        for offset, view in [(0,"front"), (320,"oblique")]:
            with Image.open(directory / view / f"frame-{tick+1:04}.png") as raw:
                frame.paste(raw.convert("RGB"), (offset,0))
            ref, fused = projected[view]
            x, y = ref[tick] + [offset,0]
            draw.ellipse((x-6,y-6,x+6,y+6),outline="black",width=4)
            draw.ellipse((x-6,y-6,x+6,y+6),outline=cyan,width=2)
            if np.isfinite(fused[tick]).all():
                x, y = fused[tick] + [offset,0]
                for color, width in [("black",4),(yellow,2)]:
                    draw.line((x-6,y,x+6,y),fill=color,width=width)
                    draw.line((x,y-6,x,y+6),fill=color,width=width)
            draw.text((offset+8,4),view.title(),font=font,stroke_width=2,stroke_fill="black")
        err = np.linalg.norm(estimate[tick]-truth[tick])*100
        draw.text((8,324),f"{tick/50:.2f} s     Ring: simulator wrist     Cross: fused wrist     3D error: {err:.1f} cm",font=font)
        for y, label, key, color in [(366,"Simulator","reference",cyan),(399,"Camera","fallback",yellow)]:
            draw.text((8,y-10),label,font=font)
            draw.line((106,y,626,y),fill="#738088",width=2)
            for i,(start,end) in enumerate(row[key],1):
                a,b = 106+104*start,106+104*end
                draw.rectangle((a,y-8,b,y+8),fill=color)
                draw.text(((a+b)/2,y),str(i),font=font,anchor="mm",fill="#142028")
            x = 106+104*tick/50
            draw.line((x,y-13,x,y+13),fill="white",width=2)
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Overlay encoding failed")
