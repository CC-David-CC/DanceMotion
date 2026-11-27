"""Publish a quarter-speed inspection clip with camera and physics event evidence."""
from pathlib import Path
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
rows=read(here/"crossings-scored.json")
qualified={f"reserved-{r['seed']}":r["side"] for r in read(here.parent/"results.json") if r["qualified"]}
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
out=here.parents[4]/"site/10/wrist-track/shoulder-crossings.mp4"
cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x440","-r","12.5","-i","-",
     "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for row in rows:
        if row["lag"] or row["policy"]!="matched" or qualified[row["clip"]]!=row["side"]:
            continue
        capture=here.parent/row["window"]/row["clip"]/"capture"
        shots=[s for s in read(capture/"scene.json")["shots"] if s["view"]=="front"]
        for shot in shots:
            canvas=Image.new("RGB",(960,440))
            draw=ImageDraw.Draw(canvas)
            for n,view in enumerate(["front","orbit"]):
                with Image.open(capture/view/f"{shot['tick']:04d}.png") as im:
                    canvas.paste(im.resize((480,360)),(480*n,0))
            draw.text((10,362),f"{row['side'].capitalize()} wrist  ·  {shot['time_s']:.2f} s  ·  Quarter speed",font=font)
            available=[e for e in row["events"] if e["available_tick"]<=shot["source_tick"]]
            msg="Awaiting crossing evidence"
            if available:
                event=available[-1]
                start,end=event["interval_s"]
                msg=f"Tracker: crossed {event['direction']} between {start:.2f} and {end:.2f} s"
            draw.text((10,387),msg,font=font,fill="yellow")
            refs=[r for r in row["reference"] if r["tick"]<=shot["source_tick"]]
            if refs:
                draw.text((10,412),f"Physics: crossed {refs[-1]['direction']} by {refs[-1]['time_s']:.2f} s",font=font,fill="cyan")
            enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("Video encoding failed")
