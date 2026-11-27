"""Make the two observers' measured intervals available to the lab conversation."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
root=here.parents[5]
site=root/'site/6'
scores=json.loads((here/'scores.json').read_text())
events_file=site/'events.json'
data=json.loads(events_file.read_text())
session='Wrist tracking in two textured rooms with a moving camera'
events=[]
for take,phrase in [('right912small','right-arm raise on tiled floor'),('wave914small','wave on wood floor')]:
    rig=json.loads((here.parent/take/'cameras.json').read_text())
    c=rig['views']['oblique']
    proj=np.array(c['projection'])@np.array(c['world_to_camera'])
    truth=np.load(root/rig['trial']/'motion.npz')['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    methods=['lite','textures']
    est=[np.load(here/take/f'frozen-room-{method}.npz') for method in methods]
    video=f'room-transfer-{take}.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x350','-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/video)],stdin=subprocess.PIPE) as proc:
        for i,t in enumerate(est[0]['ticks']):
            with Image.open(here/take/f'room/oblique/frame-{1+t:04d}.jpg') as img: frame=img.convert('RGB')
            canvas=Image.new('RGB',(640,350));draw=ImageDraw.Draw(canvas)
            for col,d in enumerate(est):
                x0=col*320
                canvas.paste(frame,(x0,30));draw.text((x0+4,7),['Pretrained phone observer','Texture-trained wrist models'][col],fill='white')
                for j in range(2):
                    for point,shape in [(truth[t,j],'ring'),(d['raw'][i,j],'cross')]:
                        if not np.isfinite(point).all():continue
                        q=proj[t]@np.r_[point,1];x,y=(1+q[:2]/q[3]*[1,-1])*160+[x0,30]
                        if shape=='ring':draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
                        else:
                            draw.line((x-5,y,x+5,y),fill='orange',width=2);draw.line((x,y-5,x,y+5),fill='orange',width=2)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    for method in methods:
        row=scores[f'{take}/room/{method}']['metrics']['raw']
        for side in ('left','right','both'):
            count=row[side]
            events.append(dict(id=f'textured-{take}-{method}-{side}',session=session,
                subject='one simulated 90% stature dancer',label=f"{phrase}, {method}, {side} wrist coverage and accuracy",
                video=video,start_s=0,end_s=len(truth)/50,measured=count['reported'],total=count['total'],within_10_cm=count['within_10cm'],
                producer='Deployed pretrained MediaPipe Lite' if method=='lite' else 'Two wrist models trained on textured backgrounds',
                method='Two synchronized JPEG views sampled at 5 Hz with supplied calibration and positive-depth triangulation. Both requires both wrists in tolerance on the same sample. Simulator truth used only for scoring.',
                uncertainty='Synthetic screen requires at least 25% sample coverage and 90% accurate among reports.',passed=count['passed']))
data['events']=[e for e in data['events'] if e['session']!=session]+events
events_file.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
