"""Play the exact sampled phone frames with causal decisions for the taller standard-arm rig."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
archive = root/'evidence/page10/phone-camera-rotation'
bank = root/'motiongpt/standing-set/clearance-bank/body-transfer'
clip = 'body-1.1-arm-1.0'
read = lambda p: json.loads(p.read_text())
keys = {(r['view'], r['tick']):k for k,r in read(bank/'images.json').items() if r['clip']==clip}
cap = bank/clip/'capture'
shots = read(cap/'scene.json')['shots']
decisions = [d for d in read(archive/'temporal-raise/decisions.json')['body_transfer'] if d['clip']==clip and d['side']==1]
assert len(decisions)==12
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
poses = {r['case']:r['poses'][0] for r in read(archive/'body-transfer/vitpose/frozen.json')['rows'] if r['view']=='direct'}
dest = root/'site/10/wrist-track/temporal-right-raise.mp4'
proc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x410','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',dest],stdin=subprocess.PIPE)
for i,d in enumerate(decisions):
    frame = Image.new('RGB',(800,410),'#19242b')
    draw = ImageDraw.Draw(frame)
    for col,view in enumerate(('front','orbit')):
        key = keys[view,d['tick']]
        with Image.open(archive/'body-transfer'/(key+'.jpg')) as im:
            image = im.convert('RGB')
        ink = ImageDraw.Draw(image)
        x,y = np.load(cap/(view+'-targets.npy'))[i,0,21]*.75-.125
        ink.ellipse((x-7,y-7,x+7,y+7),outline='cyan',width=2)
        x,y = poses[key]['points'][10]
        ink.line((x-6,y,x+6,y),fill='yellow',width=2)
        ink.line((x,y-6,x,y+6),fill='yellow',width=2)
        frame.paste(image.crop((40,25,440,337)),(col*400,0))
        draw.text((col*400+8,315),view.capitalize()+' camera',font=font)
    status = 'Two samples support a raised wrist' if d['two'] else ('Single-frame rule answered' if d['baseline'] else 'Wrist height uncertain')
    shot = next(s for s in shots if s['tick']==i and s['view']=='front')
    draw.text((8,346),f"{shot['time_s']:.2f} s    {status}",font=font)
    draw.text((8,375),'Right wrist     Cyan ring: simulator     Yellow cross: camera estimate',font=font)
    count = decisions[i+1]['source_tick']-d['source_tick'] if i+1<len(decisions) else 1
    data = frame.tobytes()
    for _ in range(count):proc.stdin.write(data)
proc.stdin.close()
assert proc.wait()==0
