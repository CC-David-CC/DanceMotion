"""Show detector boxes and RGB wrist estimates with the realized wrist projection."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from PIL import Image,ImageDraw

out=Path(__file__).resolve().parent
wave=out.parents[2]
sys.path.insert(0,str(wave.parent/'clearance-bank/wrist-model'))
import wave_views as w
from paired_arm import read
boxes={(r['view'],r['tick']):r['boxes'] for r in read(out/'boxes.json')}
poses={(r['view'],r['tick']):r['poses'] for r in read(out/'predictions.json')['rows']}
trial,=(wave/'composed-half-speed').glob('*torso1.1*/motion.npz')
with np.load(trial) as z:
    wrist=z['positions_y_up'][:,21,[0,2,1]]*[1,-1,1]
shots=read(out.parent/'camera.json')['shots']
counts={}
for v in ('front','moving'):
    n=[len(boxes[v,t]) for t in range(457)]
    counts[v]={str(i):n.count(i) for i in sorted(set(n))}
(out/'coverage.json').write_text(json.dumps(counts,indent=2)+'\n')
print(counts)
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x348','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'replay.mp4')],stdin=subprocess.PIPE) as enc:
    for t in range(457):
        frame=Image.new('RGB',(640,348),'#15232b')
        for i,v in enumerate(('front','moving')):
            with Image.open(out/'rgb/wave'/v/f'{t:04}.png') as image:
                panel=image.convert('RGB')
            draw=ImageDraw.Draw(panel)
            for x,y,b,h in boxes[v,t]:
                draw.rectangle((x,y,x+b,y+h),outline='#97cc79')
            p=poses[v,t]
            if len(p)==1 and p[0]['scores'][10]>=.2:
                x,y=p[0]['points'][10]
                draw.line((x-5,y,x+5,y),fill='yellow',width=2)
                draw.line((x,y-5,x,y+5),fill='yellow',width=2)
            e=w.extrinsics[0] if i==0 else np.diag([1,-1,-1,1])@shots[t]['world_to_camera']
            pix=np.array(w.ks[i])@(e@np.r_[wrist[t],1])[:3]
            x,y=pix[:2]/pix[2]
            draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
            draw.text((6,5),v.title(),fill='white')
            frame.paste(panel,(320*i,0))
        ImageDraw.Draw(frame).text((8,326),f'{t/50:.2f} s    Box: detector    Cross: estimated wrist    Ring: simulated wrist',fill='white')
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait()==0
