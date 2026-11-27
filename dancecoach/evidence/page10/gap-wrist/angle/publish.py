"""Overlay both frozen predictions on the reserved intermediate camera recording."""
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw
from train import here,root,trial,capture,project

out=root/'site/10/camera-gap'
seed=451
folder=capture(seed,65)
camera=json.loads((folder/'cameras.json').read_text())['views']['oblique']
with np.load(trial(seed)/'motion.npz') as m:
    world=m['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]]*[1,-1,1]
truth=project(world,camera)
with np.load(here/'training-test-predictions.npz') as predictions:
    arms=[predictions[f'{name}_{seed}_65_oblique'] for name in ('known','diverse')]
encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x346','-r','50','-i','-',
                          '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'camera-transfer.mp4')],stdin=subprocess.PIPE)
for i,joints in enumerate(truth):
    with Image.open(folder/'rgb/oblique'/f'frame-{i+1:04d}.png') as source:
        canvas=Image.new('RGB',(640,346))
        for col,method in enumerate(('One training angle','Two training angles')):
            panel=source.convert('RGB')
            draw=ImageDraw.Draw(panel)
            for arm,color in ((joints,'#00ffff'),(arms[col][i],'#ca3200')):
                pts=[tuple(p) for p in arm]
                draw.line(pts,fill=color,width=2)
                x,y=pts[-1];draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            canvas.paste(panel,(320*col,26))
            ImageDraw.Draw(canvas).text((320*col+6,6),f'{method}   {i/50:.2f} s',fill='white')
        encoder.stdin.write(canvas.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
