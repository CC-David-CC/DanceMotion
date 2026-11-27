"""Visualize gray-background wrist provenance with the frozen varied model pair."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
site=here.parents[2]/'site/6'
directory=here/'arm-heatmap-transfer/mesh-gray'
cal=json.loads(next((here/'composed-half-speed').glob('*/blender-views/calibration-and-joints.json')).read_text())
movie='planted-wave-flow.mp4'
if '--transfer' in sys.argv:
    directory=here/'arm-heatmap-transfer/bank714-gray'
    movie='wave-flow-transfer.mp4'
    trial,=(here.parent/'frozen-bank-01/right-wave-261125714').glob('*d675-arm-gravity*thigh1.1*quadratic-lean')
    with np.load(trial/'motion.npz') as motion:
        truth=motion['positions_y_up'][:,21,[0,2,1]].copy()
    truth[:,1]*=-1
for c in cal['views'].values():
    if '--transfer' in sys.argv:
        clip=np.column_stack((truth,np.ones(len(truth))))@(np.array(c['projection'])@np.array(c['world_to_camera'])).T
        c['wrist_pixels']=(clip[:,:2]/clip[:,3:4]*[.5,-.5]+.5)*320
    else:
        c['wrist_pixels']=np.asarray(c['pixels'])[:,21]
estimates = directory/'background-weights/varied-arm-flow.npz'
if '--scaled' in sys.argv:
    assert '--transfer' in sys.argv
    estimates=directory.with_name('bank714-scaled')/'background-weights/original-arm-flow.npz'
    movie='wave-flow-transfer-scaled.mp4'
framing={}
padded='--padded' in sys.argv
if padded or '--detector' in sys.argv:
    assert '--transfer' in sys.argv
    detected=directory.with_name('bank714-padded' if padded else 'bank714-detector')
    estimates=detected/'background-weights/original-arm-flow.npz'
    framing=json.loads((detected/'zoom.json').read_text())
    movie='wave-flow-transfer-padded.mp4' if padded else 'wave-flow-transfer-detector.mp4'
with np.load(estimates) as obs:
    xyz=obs['xyz'][:,3]
    age=obs['view_age_frames'][:,:,3]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x364','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/movie)],stdin=subprocess.PIPE)
for t,wrist in enumerate(xyz):
    frame=Image.new('RGB',(640,364),'#15232b')
    draw=ImageDraw.Draw(frame)
    state='No stereo wrist estimate'
    for i,(view,c) in enumerate(cal['views'].items()):
        with Image.open(directory/view/f'frame-{t+1:04}.png') as im:
            frame.paste(im.convert('RGB'),(320*i,0))
        if view in framing and t>=framing[view]['acquired_tick']:
            half=160/framing[view]['scale']
            draw.rectangle((320*i+159.5-half,159.5-half,320*i+159.5+half,159.5+half),outline='#5572bd')
        x,y=c['wrist_pixels'][t]+[320*i,0]
        draw.ellipse((x-5,y-5,x+5,y+5),outline='#008990',width=2)
        if np.isfinite(wrist).all():
            clip=np.asarray(c['projection'])@np.asarray(c['world_to_camera'])@np.r_[wrist,1]
            x,y=(clip[:2]/clip[3]*[.5,-.5]+.5)*320+[320*i,0]
            state='Stereo estimate includes optical flow' if age[:,t].max()>0 else 'Direct stereo detection'
            draw.line((x-5,y,x+5,y),fill='#bd2c52',width=2)
            draw.line((x,y-5,x,y+5),fill='#bd2c52',width=2)
    draw.text((8,322),f'{t/50:.2f} s    {state}',font=font)
    draw.text((8,342),'Ring  reference    Cross  camera estimate    Box  detector crop' if framing else 'Ring  simulator right wrist     Cross  camera estimate',font=font)
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
