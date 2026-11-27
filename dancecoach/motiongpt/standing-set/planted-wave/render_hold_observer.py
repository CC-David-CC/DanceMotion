"""Compare frozen original-pair wrist estimates on both actuated holds, oblique view."""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
site=here.parents[2]/'site/6'
cam=json.loads((here/'composed-half-speed/camera-matrices.json').read_text())['oblique']
m=np.asarray(cam['projection'])@np.asarray(cam['world_to_camera'])
def project(xyz):
    clip=np.column_stack((xyz,np.ones(len(xyz))))@m.T
    return (clip[:,:2]/clip[:,3:4]*[.5,-.5]+.5)*320
runs=[]
for rig,scale in [('thighs','0.9'),('torso','1.1')]:
    directory=here/'arm-heatmap-transfer'/('held-'+rig)
    trial,=(here/'composed-held-first').glob('*body'+scale+'*')
    with np.load(trial/'motion.npz') as a:
        true=a['positions_y_up'][:,21,[0,2,1]].copy()
        true[:,1]*=-1
    with np.load(directory/'background-weights/original-arm-flow.npz') as a:
        pred=a['xyz'][:,3]
        age=a['view_age_frames'][:,:,3].max(axis=0)
    runs.append((rig,directory,project(true),project(pred),age))
assert all(len(r[2])==487 for r in runs)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x380','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'actuated-hold-camera.mp4')],stdin=subprocess.PIPE)
for t in range(487):
    frame=Image.new('RGB',(640,380),'#15232b')
    draw=ImageDraw.Draw(frame)
    for i,(rig,directory,truth,observed,age) in enumerate(runs):
        offset=320*i
        with Image.open(directory/'oblique'/f'frame-{t+1:04}.png') as im:
            frame.paste(im.convert('RGB'),(offset,0))
        x,y=truth[t]+[offset,0]
        draw.ellipse((x-5,y-5,x+5,y+5),outline='#008990',width=2)
        status='unavailable'
        if np.isfinite(observed[t]).all():
            x,y=observed[t]+[offset,0]
            draw.line((x-5,y,x+5,y),fill='#bd2c52',width=2)
            draw.line((x,y-5,x,y+5),fill='#bd2c52',width=2)
            status='optical flow' if age[t]>0 else 'direct detection'
        draw.text((offset+8,324),f'Longer {rig}   ·   {status}',font=font)
    draw.text((8,350),f'{t/50:.2f} s    Ring  simulator wrist    Cross  camera estimate',font=font)
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
