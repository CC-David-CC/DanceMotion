"""Show commanded, desired and realized wrist vectors at their recorded time in two planes."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
site=root.parent/'site/6'
bank=root/'standing-set/frozen-bank-01/right-wave-261125714'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--torso-compensation',type=float)
comp=parser.parse_args().torso_compensation
stem='wave-wrist-diagnosis' if comp is None else 'wave-torso-compensation'
variants=[('arm-gravity','Baseline'),('arms1.75x-','1.75× arm gain') if comp is None else
          (f'torso-comp{comp:g}-arm-gravity',f'{comp:.0%} torso compensation')]
scores=json.loads((site/(stem+'.json')).read_text())['trials']
panels=[]
for prefix,_ in variants:
    row=next(r for r in scores if r['trial'].split('d675-')[1].startswith(prefix))
    with np.load(bank/row['trial']/'wrist-diagnosis.npz') as arrays:
        panels.append(dict(arrays))
t=panels[0]['time_s']
np.testing.assert_array_equal(t,panels[1]['time_s'])
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','660x628','-r','50',
                        '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/(stem+'.mp4'))],stdin=subprocess.PIPE)
for i,ts in enumerate(t):
    frame=Image.new('RGB',(660,628),'#10191f')
    draw=ImageDraw.Draw(frame)
    draw.text((8,6),f'{ts:.2f} s   Right wrist relative to shoulder',font=font)
    for x,k,c in [(8,'Target','#ffbd5f'),(132,'Command on moving torso','#cf93ff'),(392,'Realized','#80e6d7')]:
        draw.text((x,29),k,font=font,fill=c)
    for col,p in enumerate(panels):
        for view,(axis,sign) in enumerate([(0,1),(2,-1)]):
            left,top=col*330,58+view*284
            cx,cy=left+156,top+158
            draw.line((cx-120,cy,cx+120,cy),fill='#384551')
            draw.line((cx,cy-122,cx,cy+113),fill='#384551')
            draw.text((left+8,top),variants[col][1]+' · '+('front','side')[view],font=font)
            for key,color in [('target','#ffbd5f'),('command_on_body','#cf93ff'),('realized','#80e6d7')]:
                xyz=p[key][max(0,i-12):i+1]
                xy=[(cx+sign*v[axis]*200,cy-v[1]*200) for v in xyz]
                if len(xy)>1: draw.line(xy,fill=color,width=2)
                x,y=xy[-1]
                draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
            e=100*np.linalg.norm(p['target'][i]-p['realized'][i])
            draw.text((left+8,top+255),f'3D wrist error {e:.1f} cm',font=font)
    video.stdin.write(frame.tobytes())
video.stdin.close()
assert video.wait()==0
session='Right wrist target, command and motor tracking on the recovered bank wave'
if comp is not None: session='Torso rotation compensation on the recovered bank wave'
events=[]
for prefix,label in variants:
    row=next(r for r in scores if r['trial'].split('d675-')[1].startswith(prefix))
    events.append(dict(id=('wave-wrist-' if comp is None else 'wave-torso-')+prefix.strip('-'),session=session,label=label+' · target and realized wrist',
                       start_s=0,end_s=len(t)/50,video=stem+'.mp4',
                       mean_distances_cm={k:round(v,2) for k,v in row.items() if k.endswith('_cm')},
                       note='Shoulder-relative vectors; mean Euclidean distances do not add. The carried command uses actual torso pose and commanded arm joints.',
                       sole_supported_frames=row['sole_only_frames'],frames=row['motion_frames'],passed=row['qualified']))
catalog=json.loads((site/'events.json').read_text())
catalog['events']=[e for e in catalog['events'] if e.get('session')!=session]+events
(site/'events.json').write_text(json.dumps(catalog,indent=2)+'\n')
