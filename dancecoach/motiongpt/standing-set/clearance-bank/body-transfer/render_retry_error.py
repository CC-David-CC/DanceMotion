"""Display the two sampled peaks used by ViTPose in the largest-error comparison."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
read=lambda path: json.loads(path.read_text())
row=max(read(here/'retry-differences.json')['rows'],key=lambda r:abs(r['signed_error']))
clip,view=row['build'],row['view']
sheet=Image.new('RGB',(800,390),'#182634')
label=ImageFont.truetype('DejaVuSans.ttf',16)
for i,(case,folder) in enumerate([('original',here),('retry',here.with_name('body-transfer-retry'))]):
    tick=row[case]['estimated_peak_tick']
    key,=[k for k,v in read(folder/'images.json').items() if v==dict(clip=clip,view=view,tick=tick)]
    person,=read(folder/'vitpose-predictions.json')['rows'][key]
    rgb=Image.open(folder/clip/'capture'/view/f'{tick:04d}.png').convert('RGB')
    draw=ImageDraw.Draw(rgb)
    known=np.load(folder/clip/'capture'/f'{view}-targets.npy')[tick,0,[16,18,20]]
    for (x,y) in known:
        draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
    for joint in ('left_shoulder','left_elbow','left_wrist'):
        x,y=person[joint]
        draw.line((x-4,y,x+4,y),fill='yellow',width=2)
        draw.line((x,y-4,x,y+4),fill='yellow',width=2)
    x=int(known[:,0].mean())
    sheet.paste(rgb.crop((x-160,60,x+160,340)).resize((400,350)),(i*400,40))
    ImageDraw.Draw(sheet).text((i*400+8,9),f'{case.capitalize()} · model peak sample {tick+1}/12',font=label)
sheet.save(here/'retry-error.jpg',quality=93)
