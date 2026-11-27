"""Show the largest accepted error for each wrist observer on the paired source images."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

stage=Path(__file__).resolve().parent/'preview-wave-60ms/person-detector'
def load(name):
    return json.loads((stage/name).read_text())
def keyed(rows):
    return {(r['case'],r['view'],r['tick']):r for r in rows}
manifest=keyed(load('boxes.json'))
detector=keyed(load('native.json')['rows'])
poses=keyed(load('predictions.json')['rows'])
scores=load('scores.json')
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
sheet=Image.new('RGB',(960,838),'#17212a')
draw=ImageDraw.Draw(sheet)
for i,model in enumerate(('keypointrcnn','vitpose')):
    error,case,tick=max((r['error_cm'],label.split('/')[0],r['tick'])
                        for label,rows in scores.items() if label.endswith('/'+model)
                        for r in rows if r['accepted'])
    y0=i*419
    draw.text((12,y0+4),f'{model}   |   {case}   |   sample {tick+1}   |   accepted wrist error {error:.1f} cm',font=font)
    for j,view in enumerate(('front','orbit')):
        key=(case,view,tick)
        with Image.open(stage/'rgb'/manifest[key]['path']) as im:
            sheet.paste(im,(j*480,y0+29))
        truth=.75*np.load(stage.parent/case/'capture'/(view+'-targets.npy'))[tick,0,21]-.125
        if model=='vitpose':
            predicted=poses[key]['poses'][0]['points'][10]
        else:
            person,=[p for p in detector[key]['people'] if p['score']>=.8]
            predicted=person['points'][10]
        x,y=np.array(truth)+[480*j,y0+29]
        draw.ellipse((x-8,y-8,x+8,y+8),outline='#00e9ff',width=3)
        x,y=np.array(predicted)+[480*j,y0+29]
        draw.line((x-6,y,x+6,y),fill='yellow',width=3)
        draw.line((x,y-6,x,y+6),fill='yellow',width=3)
        draw.text((480*j+12,y0+391),view+'     cyan ring = truth     yellow cross = prediction',font=font)
sheet.save(stage/'largest-accepted-errors.jpg',quality=94)
