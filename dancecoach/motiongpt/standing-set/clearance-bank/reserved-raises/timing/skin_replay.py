"""Display the rendered elbow section and tracker through both descent windows."""
from pathlib import Path
import subprocess
import json
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
rows=json.loads((here/"skin-alignment.json").read_text())
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
dest=here.parents[4]/"site/10/wrist-track/elbow-surface.mp4"
cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x430","-r","12.5","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",dest]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for clip in sorted({r["clip"] for r in rows}):
        cap=here.parent/"descent"/clip/"capture"
        shots=json.loads((cap/"scene.json").read_text())["shots"]
        lookup={(r["tick"],r["view"]):r for r in rows if r["clip"]==clip and r["window"]=="descent"}
        for shot in shots:
            tick=shot["tick"]
            if shot["view"]!="front" or tick<5:continue
            frame=Image.new("RGB",(960,430))
            caption=ImageDraw.Draw(frame)
            for n,view in enumerate(("front","orbit")):
                r=lookup[shot["source_tick"],view]
                with Image.open(cap/view/f"{tick:04d}.png") as source:
                    image=source.convert("RGB")
                draw=ImageDraw.Draw(image)
                x,y=r["section_pixel"]
                draw.ellipse((x-7,y-7,x+7,y+7),outline="cyan",width=3)
                x,y=r["pivot_pixel"]
                draw.ellipse((x-2,y-2,x+2,y+2),fill="white")
                if r["detected_pixel"]:
                    x,y=r["detected_pixel"]
                    draw.line((x-6,y,x+6,y),fill="yellow",width=3)
                    draw.line((x,y-6,x,y+6),fill="yellow",width=3)
                frame.paste(image.resize((480,360)),(n*480,0))
                caption.text((n*480+7,365),f"{view.capitalize()} · First surface weighted to {r['hit_bone']}",font=font)
            caption.text((7,396),f"{r['side'].capitalize()} elbow · {shot['time_s']:.2f} s · White pivot · Cyan skin section · Yellow tracker",font=font)
            enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError("Encoding failed")
