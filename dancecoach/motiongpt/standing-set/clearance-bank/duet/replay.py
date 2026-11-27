"""Publish the evaluator's sampled duet with camera calls and simulator truth."""
import json
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent
scores=json.loads((here/'scores.json').read_text())['duet']['rows']
folder=here/'capture'
destination=here.parents[3]/'site/7/crossing/clearance-duet.mp4'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
rows={(r['tick'],r['person']):r for r in scores if r['side']=='right'}
shots=json.loads((folder/'scene.json').read_text())['shots']
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x600','-r','10','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',destination],stdin=subprocess.PIPE)
for s in shots:
    if s['view']!='front':
        continue
    tick=s['tick']
    im=Image.new('RGB',(1280,600),'#182026')
    draw=ImageDraw.Draw(im)
    for i,(view,label) in enumerate([('front','Front camera'),('orbit','Diagonal camera')]):
        with Image.open(folder/view/f'{tick:04d}.png') as frame:
            im.paste(frame,(640*i,0))
        draw.text((640*i+16,12),label,font=font,fill='white',stroke_width=1,stroke_fill='black')
    draw.text((16,485),f"{s['time_s']:.1f} s   ·   Right wrist relative to shoulder",font=font,fill='white')
    for n,color in enumerate(['Red','Green']):
        row=rows[tick,n]
        display={None:'withheld',True:'above',False:'below'}
        text=f"{color} dancer     Simulation: {display[row['above']]}     Fusion: {display[row['calls']['fusion']]}     Both views agree: {display[row['calls']['agreement']]}"
        draw.text((16,523+32*n),text,font=font,fill='white')
    proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
