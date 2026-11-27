"""Draw the two background conditions at the same simulated time and moving view."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[5]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture',type=Path,default=here)
parser.add_argument('--predictions',type=Path,default=here)
parser.add_argument('--conditions',nargs=2,default=['green','black'])
parser.add_argument('--output',type=Path,default=root/'site/10/camera-gap/open-arms-background.mp4')
args=parser.parse_args()
rig = json.loads((args.capture/'cameras.json').read_text())
c = rig['views']['oblique']
matrices = np.array(c['projection']) @ np.array(c['world_to_camera'])
truth = np.load(root/rig['trial']/'motion.npz')['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
conditions = args.conditions
predictions = {key:np.load(args.predictions/f'frozen-{key}.npz')['world_m'] for key in conditions}
def pixel(xyz,matrix):
    clip = matrix @ np.r_[xyz,1.]
    return tuple(np.round((1+clip[:2]/clip[3]*[1,-1])*160).astype(int))

output = args.output
with subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x320','-r','50',
                       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],
                      stdin=subprocess.PIPE) as encoder:
    for i,matrix in enumerate(matrices):
        panels = []
        for key in conditions:
            panel = cv2.imread(str(args.capture/key/f'rgb/oblique/frame-{i+1:04}.png'))
            for side in range(2):
                cv2.circle(panel,pixel(truth[i,side],matrix),6,(255,235,0),1,cv2.LINE_AA)
                point = predictions[key][i,side]
                if np.isfinite(point).all():
                    cv2.drawMarker(panel,pixel(point,matrix),(0,120,255),cv2.MARKER_CROSS,11,2)
            panels.append(panel)
        encoder.stdin.write(np.hstack(panels).tobytes())
    encoder.stdin.close()
    if encoder.wait(): raise RuntimeError('ffmpeg failed')
