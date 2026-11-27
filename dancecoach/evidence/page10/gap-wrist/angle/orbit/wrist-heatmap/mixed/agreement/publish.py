"""Publish the blue held-out left raise with both model estimates in original camera pixels."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
base=here.parents[1]
root=base.parents[5]
out=root/'site/10/camera-gap'
seq='left401';shirt='blue'
folder=base.parent/seq
cam=json.loads((folder/'cameras.json').read_text())
with np.load(root/cam['trial']/'motion.npz') as m:
    wrists=m['positions_y_up'][:,[20,21]][:,:,[0,2,1]]*[1,-1,1]
rows=json.loads((here/f'decisions-{seq}-{shirt}.json').read_text())['rows']
points=[np.load(d/f'pred-{seq}-{shirt}.npz')['xy'][:,:,4] for d in (base,here.parent)]
switches=np.zeros((2,2),int)
enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x378','-r','50','-i','-',
                      '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'mixed-left-raise.mp4')],stdin=subprocess.PIPE)
for t,row in enumerate(rows):
    canvas=Image.new('RGB',(640,378))
    for i,v in enumerate(('front','oblique')):
        c=cam['views'][v]
        ext=np.array(c['world_to_camera']);P=np.array(c['projection'])@(ext[t] if ext.ndim==3 else ext)
        q=np.c_[wrists[t],np.ones(2)]@P.T
        true=(1+q[:,:2]/q[:,3,None]*[1,-1])*160
        with Image.open(folder/shirt/'rgb'/v/f'frame-{t+1:04d}.png') as im:panel=im.convert('RGB')
        draw=ImageDraw.Draw(panel);x,y=true[0];draw.ellipse((x-5,y-5,x+5,y+5),outline='#00ffff',width=2)
        for k,color in enumerate(('#b90020','#fff000')):
            p=points[k][i,t];left,right=np.linalg.norm(true-p,axis=1)
            switches[k,i]+=int(right<left)
            x,y=p;draw.line((x-4,y,x+4,y),fill=color,width=2);draw.line((x,y-4,x,y+4),fill=color,width=2)
        canvas.paste(panel,(320*i,20))
    draw=ImageDraw.Draw(canvas)
    draw.text((6,2),'Fixed camera',fill='white');draw.text((326,2),'Moving camera',fill='white')
    state='accepted' if 'raw' in row['accepted'] else 'withheld'
    draw.text((6,342),f'{t/50:.2f} s   Left wrist   Two-model estimate: {state}',fill='white')
    draw.text((6,358),'Red: wave-only model    Yellow: mixed-motion model    Cyan: simulated left wrist',fill='white')
    enc.stdin.write(canvas.tobytes())
enc.stdin.close();assert enc.wait()==0
(here/'side-diagnostic.json').write_text(json.dumps(dict(sequence=seq,shirt=shirt,frames=len(rows),views=['front','oblique'],
    closer_to_opposite_wrist={'wave_only':switches[0].tolist(),'mixed':switches[1].tolist()}),indent=2)+'\n')
with ZipFile(out/'arm-agreement.zip','w',ZIP_DEFLATED) as archive:
    for p in (here/'bundle').iterdir():archive.write(p,p.name)
    for d,label in [(base,'waves'),(here.parent,'mixed')]:
        for name in ('training.json','run.json','results.json'):
            archive.write(d/name,label+'/'+name)
    archive.write(here/'results.json','agreement-results.json')
print(switches)
