"""Replay synchronized 5 Hz observations with each wrist decision and its physics reference."""
from pathlib import Path
import json
import subprocess

from PIL import Image,ImageDraw,ImageFont

root = Path(__file__).resolve().parents[2]
archive = root/'evidence/page10/phone-camera-rotation'
fixture = root/'motiongpt/standing-set/clearance-bank/open-arms-5hz'
read = lambda p: json.loads(p.read_text())
images = {(m['view'],m['tick']):key for key,m in read(fixture/'images.json').items()}
rows = read(archive/'open-arms-5hz/vitpose/stereo-scores.json')['rows']
results = {(r['tick'],r['side']):r for r in rows}
decisions = {(r['tick'],r['side']):r for r in read(archive/'temporal-raise/decisions.json')['open_arms_5hz']}
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
dest = root/'site/10/wrist-track/open-arms-stereo.mp4'
proc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x432','-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',dest],stdin=subprocess.PIPE)
for tick in sorted({r['tick'] for r in rows}):
    frame = Image.new('RGB',(800,432),'#18222a')
    draw = ImageDraw.Draw(frame)
    for i,view in enumerate(('front','orbit')):
        with Image.open(archive/'open-arms-5hz'/(images[view,tick]+'.jpg')) as im:
            frame.paste(im.crop((40,25,440,337)),(400*i,0))
        draw.text((400*i+8,313),view.capitalize()+' camera',font=font)
    for side,label in enumerate(('Left wrist','Right wrist')):
        r = results[tick,side]
        d = decisions[tick,side]
        estimate = 'uncertain'
        if d['baseline']:
            estimate = 'above' if r['screened']['height_m']>0 else 'below'
        elif d['two']:
            estimate = 'above'
        draw.text((8,350+side*33),f"{label}     Camera pair: {estimate}     Simulator: {100*r['actual_m']:+.1f} cm relative to shoulder",font=font)
    proc.stdin.write(frame.tobytes())
proc.stdin.close()
assert proc.wait()==0
