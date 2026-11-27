from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
bank=Path(__file__).resolve().parent
original=bank/'camera-test/left-raise/capture'
fixed=bank/'corrected-feet/capture'
tick=0
points=np.load(original/'orbit-targets.npy')[tick,0,[7,8,10,11]]
x,y=points.mean(0).round().astype(int)
box=(x-59,y-59,x+60,y+40)
plate=Image.new('RGB',(714,332),'#17232a')
draw=ImageDraw.Draw(plate)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
for i,(path,title) in enumerate(((original/'orbit','Original foot skin'),(fixed/'front','Fitted to simulated soles'))):
    with Image.open(path/f'{tick:04d}.png') as im:
        plate.paste(im.convert('RGB').crop(box).resize((357,297)),(357*i,35))
    draw.text((357*i+7,5),title,font=font,fill='white')
plate.save(bank.parents[2]/'site/6/confirmed-raise/ankles.jpg',quality=96)
