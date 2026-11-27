"""Render sampled frontal observations together, holding each until its next native time."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import subprocess

here=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
rigs=read(here/'scores.json')['rigs']
pred=read(here/'vitpose-predictions.json')['rows']
mapping=read(here/'images.json')
keys={(m['clip'],m['tick']):k for k,m in mapping.items() if m['view']=='front'}
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
names=['body-0.9-arm-1.0','body-1.1-arm-1.0','body-0.9-arm-1.05','body-1.1-arm-0.95']
template=read(here/names[0]/'capture/scene.json')['shots'][:12]
dest=here.parents[3]/'site/10/wrist-track/raise-proportions.mp4'
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x720','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',dest],stdin=subprocess.PIPE)
for tick,shot in enumerate(template):
    frame=Image.new('RGB',(640,720),'#172028')
    ink=ImageDraw.Draw(frame)
    for n,name in enumerate(names):
        cap=here/name/'capture'
        meta=read(cap/'scene.json')['source']
        x=(n%2)*320;y=(n//2)*360
        with Image.open(cap/'front'/f'{tick:04d}.png') as im:
            image=im.convert('RGB')
        draw=ImageDraw.Draw(image)
        wx,wy=np.load(cap/'front-targets.npy')[tick,0,21]
        draw.ellipse([wx-6,wy-6,wx+6,wy+6],outline='cyan',width=2)
        hands=pred[keys[name,tick]]
        if len(hands)==1 and 'right_wrist' in hands[0]:
            px,py=hands[0]['right_wrist']
            draw.line([px-6,py,px+6,py],fill='yellow',width=2)
            draw.line([px,py-6,px,py+6],fill='yellow',width=2)
        frame.paste(image.crop((150,85,470,385)),(x,y))
        label=f"{meta['stature']:.0%} stature · {meta['arm_ratio']:.0%} arm ratio"
        ink.text((x+8,y+305),label,font=font,fill='white')
        row=next(r for r in rigs[name]['rows'] if r['tick']==tick and r['side']=='right')
        estimate='unknown' if row['estimate'] is None else f"{row['estimate']:+.2f}"
        ink.text((x+8,y+330),f"Sim {row['world_height_arm_lengths']:+.2f}   Model {estimate}",font=font,fill='white')
    holds=template[tick+1]['source_tick']-shot['source_tick'] if tick<11 else 1
    data=frame.tobytes()
    for _ in range(holds):proc.stdin.write(data)
proc.stdin.close()
assert proc.wait()==0
