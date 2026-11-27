"""Show the freshest front and delayed second view at quarter speed."""
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
samples = read(here/"frozen.json")
images = read(here/"images.json")
lookup = {(m["clip"],m["view"],m["source_tick"]):m["tick"] for m in images.values()}
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
out = here.parents[4]/"site/10/wrist-track/camera-delay.mp4"
cmd = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x420",
       "-r","12.5","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
    for run in read(here.parent/"results.json"):
        if not run["qualified"]:
            continue
        side, clip = run["side"], f"reserved-{run['seed']}"
        for r in samples:
            if (r["clip"],r["side"],r["delay_ticks"],r["policy"])!=(clip,side,4,"latest"):
                continue
            canvas = Image.new("RGB",(960,420))
            draw = ImageDraw.Draw(canvas)
            for offset,view in enumerate(["front","orbit"]):
                tick = r[view]
                idx = lookup[clip,view,tick]
                with Image.open(here/clip/"capture"/view/f"{idx:04d}.png") as im:
                    canvas.paste(im.resize((480,360)),(480*offset,0))
                age = (r["now"]-tick)*20
                draw.text((10+480*offset,364),f"{view.capitalize()}   {(tick+1)/50:.2f} s   ·   {age} ms old",font=font)
            draw.text((10,390),f"{side.capitalize()} raise   ·   Quarter speed",font=font)
            if age>80:
                draw.text((490,390),"Dropped frame · previous image held",font=font,fill="yellow")
            encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Video encoding failed")
