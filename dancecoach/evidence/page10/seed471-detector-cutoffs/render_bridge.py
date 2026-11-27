"""Render the archived two-camera 18+4 dropout trial at its 5 Hz source rate."""
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
rows=json.loads((here/'bridge-wrist-decisions.json').read_text())['18+4']
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
output=here.parents[2]/'site/10/wrist-bridge.mp4'
frames=[]
for row in rows:
    frame=row['frame']
    image=Image.new('RGB',(640,384),'#182634')
    draw=ImageDraw.Draw(image)
    for offset,view in ((0,'front'),(320,'oblique')):
        missing=view=='oblique' and 18<=frame<=21
        if missing:
            assert row[view] is None
            draw.text((480,164),'Camera sample missing',anchor='mm',font=font,fill='white')
        else:
            with Image.open(here/'rgb/raise'/view/f'{frame:03}.jpg') as source:
                image.paste(source,(offset,32))
        draw.text((offset+10,4),view.capitalize(),font=font,fill='white')
        if row[view] is not None:
            x,y=row[view]
            x+=offset;y+=32
            draw.ellipse((x-6,y-6,x+6,y+6),outline='#003d41',width=4)
            draw.ellipse((x-5,y-5,x+5,y+5),outline='#00ffdc',width=2)
    status='Frame '+str(frame)
    if frame==1:status+='   Right wrist selected in oblique view'
    if missing:status+='   Front view keeps the wrist track'
    if row['transfer']=='front to oblique':status+='   Oblique wrist reidentified from the front view'
    draw.text((10,357),status,font=font,fill='white')
    frames.append(image.tobytes())
subprocess.run(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x384',
                '-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],
               input=b''.join(frames),check=True)
