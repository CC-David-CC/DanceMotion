"""Replay the cuff-based measurement, its reference joint, and omissions at source time."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
root=here.parents[6]
lab=root/'site/6'
session='Which hand? Right wrist cuff and anatomical side audit'
path=lab/'events.json'
log=json.loads(path.read_text())
events=[]
for take,phrase in [('right912small','tiled-floor right raise'),('wave914small','wood-floor wave')]:
    folder=here/'cuff'/take
    video=f'right-cuff-{take}.mp4'
    rig=json.loads((folder/'cameras.json').read_text())
    native=np.load(root/rig['trial']/'motion.npz')['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    rows=json.loads((folder/'marker-estimates.json').read_text())
    score=json.loads((here/'cuff/marker-scores.json').read_text())[take]
    event=dict(session=session,subject='one simulated dancer, 90% stature',video=video,
               producer='MuJoCo named right wrist and two calibrated simulated RGB cameras at 5 Hz',
               uncertainty='Two synthetic takes with one distinctly colored wrist and supplied camera calibration.')
    events.append(dict(event,id='right-cuff-'+take,label='Right wrist cuff tracking coverage and accuracy during '+phrase,
                       start_s=0,end_s=len(native)/50,measured=score['color']['reported'],total=len(rows),
                       within_10_cm=score['color']['within_10cm'],mean_error_cm=round(score['color']['mean_cm'],2),
                       method='Triangulation of magenta-pixel centroids in quality-88 JPEGs. Scored against the named right wrist.'))
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x350','-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(lab/video)],stdin=subprocess.PIPE) as enc:
        for row in rows:
            i=row['tick']
            canvas=Image.new('RGB',(640,350));draw=ImageDraw.Draw(canvas)
            for col,v in enumerate(('front','oblique')):
                cam=rig['views'][v];ext=np.array(cam['world_to_camera'])
                matrix=np.array(cam['projection'])@(ext[i] if ext.ndim==3 else ext)
                img=Image.open(here/'cuff/observations'/take/'room'/v/f'frame-{i+1:04d}.jpg').convert('RGB')
                pen=ImageDraw.Draw(img)
                for mark,xyz in [('target',native[i]),('estimate',row['color'])]:
                    if xyz is None:continue
                    q=matrix@np.r_[xyz,1]
                    x,y=(1+q[:2]/q[3]*[1,-1])*160
                    if mark=='target':pen.ellipse((x-6,y-6,x+6,y+6),outline='cyan',width=2)
                    else:
                        pen.line((x-4,y,x+4,y),fill='yellow',width=2)
                        pen.line((x,y-4,x,y+4),fill='yellow',width=2)
                canvas.paste(img,(col*320,30));draw.text((col*320+5,8),v+' camera',fill='white')
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close(); assert enc.wait()==0
log['events']=[e for e in log['events'] if e['session']!=session]+events
path.write_text(json.dumps(log,indent=2,ensure_ascii=False)+'\n')
