"""Show both camera predictions against the simulator on the two-wave evaluation."""
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
cam_file=root/'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
views=json.loads(cam_file.read_text())['views']
video=cv2.VideoCapture(str(root/'site/10/wave-420-two-views-50hz.mp4'))
pred=np.load(here/'wave-kernel-four-predictions.npz')
out=root/'site/10/wave-tracking-50hz.mp4'
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x360','-r','50',
                       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE) as encoder:
    for i in range(len(pred['420'])):
        ok,image=video.read()
        assert ok
        canvas=np.zeros((360,640,3),np.uint8)
        canvas[:320]=np.hstack(np.split(image,2,axis=0))
        for panel,view in enumerate(('front','oblique')):
            offset=np.array([320*panel,0])
            true=np.asarray(views[view]['pixels'][i][21])
            estimated=pred[f'420_{view}_pixels'][i,2]
            cv2.circle(canvas,tuple(true.round().astype(int)+offset),6,(255,255,0),2)
            cv2.drawMarker(canvas,tuple(estimated.round().astype(int)+offset),(0,255,255),cv2.MARKER_CROSS,14,2)
        cv2.putText(canvas,f'{i/50:.2f} s    Front / oblique    Yellow: estimate    Cyan: simulated wrist',
                    (8,345),cv2.FONT_HERSHEY_SIMPLEX,.49,(240,240,240),1,cv2.LINE_AA)
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
video.release()
