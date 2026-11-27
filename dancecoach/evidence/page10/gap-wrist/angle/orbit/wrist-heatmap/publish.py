"""Render the held-out raise and package the runnable synthetic observer."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import json
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
root=here.parents[5]
out=root/'site/10/camera-gap'
folder=here.parent/'471'
trial=root/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x'
with np.load(trial/'motion.npz') as m:world=m['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
cam=json.loads((folder/'cameras.json').read_text())['views']
rows=json.loads((here/'decisions-471-green.json').read_text())['rows']
proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'heatmap-raise.mp4')],stdin=subprocess.PIPE)
for t,row in enumerate(rows):
    canvas=Image.new('RGB',(640,360))
    for j,v in enumerate(('front','oblique')):
        c=cam[v]
        ext=np.asarray(c['world_to_camera']);mat=np.asarray(c['projection'])@(ext if ext.ndim==2 else ext[t])
        q=mat@np.r_[world[t],1]
        x,y=(1+q[:2]/q[3]*[1,-1])*160
        with Image.open(folder/'green/rgb'/v/f'frame-{t+1:04d}.png') as im:panel=im.convert('RGB')
        draw=ImageDraw.Draw(panel)
        draw.ellipse((x-4,y-4,x+4,y+4),outline='#00ffff',width=2)
        x,y=row['pixels'][j]
        draw.line((x-5,y,x+5,y),fill='#ac3100',width=2);draw.line((x,y-5,x,y+5),fill='#ac3100',width=2)
        canvas.paste(panel,(320*j,16))
    draw=ImageDraw.Draw(canvas)
    draw.text((6,1),'Fixed camera                                     Moving camera',fill='white')
    state='accepted' if '1px-5cm' in row['accepted'] else 'withheld'
    error=100*np.linalg.norm(world[t]-row['world_m']) if 'world_m' in row else float('nan')
    draw.text((6,340),f'{t/50:.2f} s   Strict geometry check: {state}   Reference error: {error:.1f} cm',fill='white')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close();assert proc.wait()==0
with ZipFile(out/'arm-heatmaps.zip','w',ZIP_DEFLATED) as z:
    for name in ('arm-heatmaps.pt','model.py','infer.py','run.py','README.txt','training.json','run.json','results.json','sample.png','expected.json','training.npz'):
        z.write(here/name,name)
