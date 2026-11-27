"""Display the mixed model's oblique wrist prediction on the same three scenes."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw

here = Path(__file__).resolve().parent
folder = here/'arm-heatmap-transfer'
capture, = (here/'composed-half-speed').glob('*body1.1*/blender-views')
cal = json.loads((capture/'calibration-and-joints.json').read_text())
truth = np.array(cal['views']['oblique']['pixels'])[:,21]
panels = [(capture/'oblique','rgb',folder,'Skeleton on black'),
          (folder/'mesh-black/oblique','frame',folder/'mesh-black','Body mesh on black'),
          (folder/'mesh-gray/oblique','frame',folder/'mesh-gray','Body mesh on gray')]
predictions = []
for _,_,path,_ in panels:
    with np.load(path/'pred-wave-oblique.npz') as a:
        predictions.append(a['mixed'][:,5])
output = here.parents[2]/'site/6/composed-wave-appearance.mp4'
encoder = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x356','-r','50',
                            '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
for tick, label in enumerate(truth):
    frame = Image.new('RGB',(960,356),'#151820')
    draw = ImageDraw.Draw(frame)
    for k,(images,prefix,_,caption) in enumerate(panels):
        offset = 320*k
        with Image.open(images/f'{prefix}-{tick+1:04}.png') as im:
            frame.paste(im.convert('RGB'),(offset,0))
        x,y = label+[offset,0]
        draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
        x,y = predictions[k][tick]+[offset,0]
        draw.line((x-5,y,x+5,y),fill='yellow',width=2)
        draw.line((x,y-5,x,y+5),fill='yellow',width=2)
        draw.text((offset+8,321),caption+'\nCyan ring: reference   Yellow cross: prediction',fill='white')
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
