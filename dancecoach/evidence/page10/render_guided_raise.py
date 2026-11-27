"""Overlay post-evaluation wrist predictions and projected references on the two input views."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
config=json.loads((here/'raise-crop-results.json').read_text())['trials']['seed471']
cams=json.loads((root/config['calibration']).read_text())['views']
clip=cv2.VideoCapture(str(here/'raise-right-471-two-views.mp4'))
with np.load(here/'guided-raise-predictions.npz') as saved:
    predicted=[saved['front_guided'][:,2],saved['oblique'][:,2]]
out=root/'site/10/guided-raise-replay.mp4'
encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x368','-r','5',
                          '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
for t in range(len(predicted[0])):
    ok,image=clip.read()
    assert ok
    canvas=np.zeros((368,640,3),np.uint8)
    canvas[:320]=np.hstack(np.split(image,2,axis=0))
    for i,view in enumerate(('front','oblique')):
        shift=np.array([320*i,0])
        actual=np.array(cams[view]['pixels'][t*10][21])
        cv2.circle(canvas,tuple(actual.round().astype(int)+shift),6,(255,255,0),2,cv2.LINE_AA)
        pt=predicted[i][t]
        if np.isfinite(pt).all():
            cv2.drawMarker(canvas,tuple(pt.round().astype(int)+shift),(0,255,255),cv2.MARKER_CROSS,13,2)
        tag=('Front: guided search' if i==0 else 'Oblique: pose estimate')
        cv2.putText(canvas,tag,(8+320*i,338),cv2.FONT_HERSHEY_SIMPLEX,.50,(235,235,235),1,cv2.LINE_AA)
    cv2.putText(canvas,f'{t/5:.1f} s    Yellow cross: estimate    Cyan ring: projected wrist',
                (8,359),cv2.FONT_HERSHEY_SIMPLEX,.48,(235,235,235),1,cv2.LINE_AA)
    encoder.stdin.write(canvas.tobytes())
clip.release()
encoder.stdin.close()
assert encoder.wait()==0
