"""Draw original, refined, and reference wrists on the held-out wave 481."""
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np

root=Path(__file__).resolve().parents[1]
folder=root/'dataset/wrist-patch-refiner'
rows=json.loads((root/'dataset/wave-481-dropouts/vitpose-full-frame-observations.json').read_text())['rows']
trial=root/'motiongpt/standing-set/candidates/right-wave-261125481/standing-controller-50hz-d450'
cal=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
pixels=np.load(folder/'wave-481-pixels.npz')['pixels']
movie=cv2.VideoCapture(str(root/'evidence/page10/wave-481-50hz.mp4'))
output=folder/'wave-481-comparison.mp4'
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','640x360','-framerate','50','-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
    for frame,pair in enumerate(pixels):
        ok,image=movie.read()
        assert ok
        canvas=np.zeros((360,640,3),dtype=np.uint8)
        for i,v in enumerate(('front','oblique')):
            crop=image[i*320:(i+1)*320]
            for point,col,radius in [(cal[v]['pixels'][frame][21],(255,255,0),8),(rows[2*frame+i]['wrist_px'],(30,140,255),5),(pair[i],(180,255,70),2)]:
                if point is not None and np.isfinite(point).all():
                    cv2.circle(crop,tuple(np.rint(point).astype(int)),radius,col,1,cv2.LINE_AA)
            canvas[:320,i*320:(i+1)*320]=crop
        for x,label,color in [(15,'Truth',(255,255,0)),(155,'ViTPose',(30,140,255)),(330,'Refined wrist',(180,255,70))]:
            cv2.putText(canvas,label,(x,347),cv2.FONT_HERSHEY_SIMPLEX,.65,color,1,cv2.LINE_AA)
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
movie.release()
