"""Illustrate the same sampled arm in each framing condition using archived predictions."""
from pathlib import Path
import subprocess
import json
import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
out=root/'site/10/camera-gap'
video=root/'site/10/wave-420-two-views-50hz.mp4'
raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select=eq(n\\,50),crop=320:320:0:320',
                             '-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'])
im=np.frombuffer(raw,np.uint8).reshape(320,320,3)
cam=root/'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
target=np.array(json.loads(cam.read_text())['views']['oblique']['pixels'])[50,[17,19,21]]
panels=Image.new('RGB',(640,350))
with np.load(here/'aligned-predictions.npz') as predictions:
    for i,name in enumerate(('unaligned','selected')):
        panel=Image.fromarray(np.pad(im,((0,0),(32,0),(0,0)),mode='edge')[:,:320])
        draw=ImageDraw.Draw(panel)
        for joints,color in [(target+[32,0],'#00ffff'),(predictions['420_oblique_32_'+name][5],'#e02b00')]:
            points=[tuple(p) for p in joints]
            draw.line(points,fill=color,width=3)
            x,y=points[-1];draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        panels.paste(panel,(320*i,30))
        ImageDraw.Draw(panels).text((320*i+8,8),['Original estimator','With horizontal alignment'][i],fill='white')
panels.save(out/'horizontal-framing.png')
