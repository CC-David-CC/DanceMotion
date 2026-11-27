"""Show the two images underlying the grouped model's largest left-arm peak on the retry."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
folder=here.parent/'reserved-raises/original-rig'
clip='reserved-2611253102'
read=lambda p:json.loads(p.read_text())
estimates=read(here/'frozen-estimates.json')['grouped/original/retry/left']
tick=max((i for i,v in enumerate(estimates) if v is not None),key=estimates.__getitem__)
pred=read(folder/'vitpose-predictions.json')['rows']
mapping=read(folder/'images.json')
cap=folder/clip/'capture'
sheet=Image.new('RGB',(800,385),'#182634')
font=ImageFont.truetype('DejaVuSans.ttf',15)
for i,view in enumerate(('front','orbit')):
    key,=[k for k,m in mapping.items() if m==dict(clip=clip,tick=tick,view=view)]
    pose,=pred[key]
    truth=np.load(cap/(view+'-targets.npy'))[tick,0,[16,18,20]]
    image=Image.open(cap/view/f'{tick:04d}.png').convert('RGB')
    draw=ImageDraw.Draw(image)
    for x,y in truth:
        draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
    for name in ('left_shoulder','left_elbow','left_wrist'):
        x,y=pose[name]
        draw.line((x-5,y,x+5,y),fill='yellow',width=2)
        draw.line((x,y-5,x,y+5),fill='yellow',width=2)
    x=int(truth[:,0].mean())
    sheet.paste(image.crop((x-160,60,x+160,340)).resize((400,350)),(i*400,35))
    ImageDraw.Draw(sheet).text((i*400+8,7),f'{view.capitalize()} · retry sample {tick+1} of 12',font=font)
sheet.save(here/'quiet-arm.jpg',quality=93)
