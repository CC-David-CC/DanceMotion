"""Publish the three synchronized builds of wave 451 with separate physical and RGB evidence."""
import json
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
base=here.parents[1]
orbit=base.parent
root=base.parents[5]
out=root/'site/6'
video='mirrored-three-build-wave.mp4'
session='Mirrored wrist tracking across three body sizes on wave 451'
events=[];panels=[]
for key,name in [('451small','90% build'),('451','100% build'),('451large','110% build')]:
    folder=orbit/key
    camera=json.loads((folder/'cameras.json').read_text())
    trial=root/camera.get('trial','motiongpt/standing-set/candidates/right-wave-261125451/standing-controller-50hz-d450')
    motion=trial/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==camera['motion_sha256']
    with np.load(motion) as m:
        xyz=m['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]]*[1,-1,1]
    height=(xyz[:,2,2]-xyz[:,0,2])/np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(axis=1)
    peak=int(height.argmax())
    cam=camera['views']['oblique'];projection=np.asarray(cam['projection'])@cam['world_to_camera']
    q=(projection@np.c_[xyz[:,2],np.ones(len(xyz))][:,:,None])[:,:,0]
    uv=(1+q[:,:2]/q[:,3,None]*[1,-1])*160
    with np.load(here/f'pred-{key}-green.npz') as d:pred=d['xy'][1,:,5]
    decisions=json.loads((here/'agreement'/f'decisions-{key}-green.json').read_text())['rows']
    accepted=['raw' in r['accepted'] for r in decisions]
    accuracy=sum(100*np.linalg.norm(xyz[r['tick'],2]-r['world_m'])<=10 for r in decisions if 'raw' in r['accepted'])
    event=dict(session=session,subject=name,video=video,producer='MuJoCo realized trajectory and calibrated RGB heatmaps. Green shirt, 50 Hz; each size performed the same generated source.',
        source_motion_sha256=camera['motion_sha256'])
    events.append(dict(event,id='mirror-peak-'+key,label=name+' simulated peak right wrist height',
        start_s=peak/50,end_s=(peak+1)/50,tick=peak,peak_above_shoulder_arm_lengths=round(float(height[peak]),4),
        method='Simulated vertical wrist minus shoulder, divided by that build’s upper arm plus forearm lengths. Video time starts at zero.'))
    events.append(dict(event,id='mirror-coverage-'+key,label=name+' wrist observation coverage',
        start_s=0,end_s=len(xyz)/50,measured=sum(accepted),total=len(xyz),within_10_cm=int(accuracy),
        method='Both observers agree within 4 pixels in each view, then triangulate their mean. Distances scored after inference using the simulation.'))
    panels.append((name,folder,uv,pred,accepted))
proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x370','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/video)],stdin=subprocess.PIPE)
for i in range(len(panels[0][2])):
    canvas=Image.new('RGB',(960,370));draw=ImageDraw.Draw(canvas)
    for col,(name,folder,uv,pred,accepted) in enumerate(panels):
        with Image.open(folder/'green/rgb/oblique'/f'frame-{i+1:04d}.png') as im:panel=im.convert('RGB')
        pen=ImageDraw.Draw(panel)
        x,y=uv[i];pen.ellipse((x-4,y-4,x+4,y+4),outline='#00ffff',width=2)
        x,y=pred[i];pen.line((x-4,y,x+4,y),fill='#ad1900',width=2);pen.line((x,y-4,x,y+4),fill='#ad1900',width=2)
        canvas.paste(panel,(col*320,20))
        draw.text((col*320+5,2),name,fill='white')
        draw.text((col*320+5,342),'3D wrist '+('accepted' if accepted[i] else 'withheld'),fill='white')
    draw.text((6,355),f'{i/50:.2f} s    Red: mirrored model     Cyan: simulated right wrist',fill='white')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close();assert proc.wait()==0
path=out/'events.json'
data=json.loads(path.read_text());data['events']=[e for e in data['events'] if e['session']!=session]+events
path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
print([(e['subject'],e.get('peak_above_shoulder_arm_lengths'),e.get('measured')) for e in events])
