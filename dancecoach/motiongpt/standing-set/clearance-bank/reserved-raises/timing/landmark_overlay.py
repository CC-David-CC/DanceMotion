"""Inspect the center descent frame from each clip with its measured image landmarks."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent
folder=here.parent/"descent"
read=lambda p:json.loads(p.read_text())
mapping=read(folder/"images.json")
observations=read(folder/"vitpose-predictions.json")["rows"]
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
for record in read(here.parent/"results.json"):
    if not record["qualified"]:continue
    side=record["side"]
    clip=f"reserved-{record['seed']}"
    offset=int(side=="right")
    capture=folder/clip/"capture"
    frame=Image.new("RGB",(960,402))
    for n,view in enumerate(("front","orbit")):
        tick=16
        key=next(k for k,v in mapping.items() if (v["clip"],v["view"],v["tick"])==(clip,view,tick))
        with Image.open(capture/view/f"{tick:04d}.png") as image:
            tile=image.convert("RGB")
        joints=np.array([16,18,20])+offset
        projected=np.load(capture/(view+"-targets.npy"))[tick,0,joints]
        observed=[observations[key][0][side+"_"+j] for j in ("shoulder","elbow","wrist")]
        draw=ImageDraw.Draw(tile)
        for points,color in [(projected,"cyan"),(observed,"yellow")]:
            draw.line([tuple(p) for p in points],fill=color,width=3)
            for x,y in points:
                draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        frame.paste(tile.resize((480,360)),(480*n,0))
    ImageDraw.Draw(frame).text((10,372),f"{side.capitalize()} arm lowering   ·   Yellow: tracker     Cyan: projected MuJoCo arm",font=font)
    frame.save(here.parents[4]/f"site/10/wrist-track/{side}-elbow-evidence.png")
