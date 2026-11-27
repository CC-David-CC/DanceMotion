import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
root=here.parents[4]
out=root/'site/10/camera-gap'
seed=451
folder=here/str(seed)
cam=json.loads((folder/'cameras.json').read_text())
trial=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450'
with np.load(trial/'motion.npz') as m:world=m['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
rows=[r for r in json.loads((folder/'green/scored.json').read_text()) if r['method']=='kernel']
assert len(rows)==len(world)
encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x376','-r','50','-i','-',
                          '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'orbit-qualification.mp4')],stdin=subprocess.PIPE)
for row in rows:
    tick=row['tick']
    canvas=Image.new('RGB',(640,376))
    for j,v in enumerate(('front','oblique')):
        c=cam['views'][v]
        ext=np.asarray(c['world_to_camera'])
        matrix=np.asarray(c['projection'])@(ext[tick] if ext.ndim==3 else ext)
        q=matrix@np.r_[world[tick],1.]
        x,y=(1+q[:2]/q[3]*[1,-1])*160
        with Image.open(folder/'green/rgb'/v/f'frame-{tick+1:04d}.png') as im:panel=im.convert('RGB')
        draw=ImageDraw.Draw(panel); draw.ellipse((x-4,y-4,x+4,y+4),outline='#00ffff',width=2)
        a,b=row['pixels'][j]
        draw.line((a-5,b,a+5,b),fill='#b83100',width=2);draw.line((a,b-5,a,b+5),fill='#b83100',width=2)
        canvas.paste(panel,(320*j,20))
    draw=ImageDraw.Draw(canvas)
    draw.text((6,2),'Fixed camera',fill='white');draw.text((326,2),'Moving camera',fill='white')
    state='accepted' if '1px-5cm' in row['accepted'] else 'withheld'
    draw.text((8,343),f"{tick/50:.2f} s   Geometry check: {state}   Measured 3D error: {row['error_cm']:.1f} cm",fill='white')
    draw.text((8,358),'Red cross: estimated wrist    Cyan ring: projected wrist',fill='white')
    encoder.stdin.write(canvas.tobytes())
encoder.stdin.close();assert encoder.wait()==0
selected=[r for r in rows if '1px-5cm' in r['accepted']]
for r in (min(selected,key=lambda r:r['error_cm']),max(selected,key=lambda r:r['error_cm'])):
    print(r['tick']/50,r['error_cm'],r['max_reprojection_px'],r['sensitivity_m'])
