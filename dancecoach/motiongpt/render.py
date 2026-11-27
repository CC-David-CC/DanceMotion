"""Fixed oblique view of HumanML3D joints with common scale across a clip."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw

folder=Path(sys.argv[1])
with np.load(folder/'motion.npz') as recording:
    xyz = recording['positions_y_up']
    fps = round(1 / np.median(np.diff(recording['time_s']))) if 'time_s' in recording else 20
chains=((0,1,4,7,10),(0,2,5,8,11),(0,3,6,9,12,15),(9,13,16,18,20),(9,14,17,19,21))
x,y,z=xyz.transpose(2,0,1)
screen=np.stack((0.86*x+0.5*z,-y+0.12*z),axis=-1)
lo=screen.min((0,1));hi=screen.max((0,1))
screen=(screen-(hi+lo)/2)*min(560/(hi[0]-lo[0]),410/(hi[1]-lo[1]))+[320,240]
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'preview.mp4')],stdin=subprocess.PIPE) as encoder:
    for pose in screen:
        img=Image.new('RGB',(640,480),'#182634');draw=ImageDraw.Draw(img)
        for chain,color in zip(chains,['#67cec4','#eda87b','#e8d9bc','#67cec4','#eda87b']):
            draw.line([tuple(pose[i]) for i in chain],fill=color,width=7)
        encoder.stdin.write(img.tobytes())
    encoder.stdin.close()
    if encoder.wait():raise RuntimeError('Video encoding failed')
