"""Show the estimated and measured left wrist height on both simulated builds."""
import json
import subprocess
import cv2
import numpy as np
from bilateral_tracker import root, cameras, truth, project
from wrist_height_check import source, out

rows = json.loads((source/'results.json').read_text())['trials']
panels = []
for name in ('open-2','open-3'):
    row = rows[name]
    xyz = truth(root/row['trial'])
    actual = xyz[:,2,2] > xyz[:,0,2]
    points = project(xyz,cameras(root/row['camera'])['front'])[:,2]
    with np.load(out/(name+'.npz')) as data:
        decision = data['left_decision']
    with np.load(source/row['prediction']) as data:
        predicted = data['front'][:,2]
    panels.append((cv2.VideoCapture(str(root/row['media'])),actual,points,decision,predicted))

video = root/'site/10/wave-check/left-wrist-height.mp4'
names = {-1:'below',0:'uncertain',1:'above'}
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x392',
                       '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE) as enc:
    for i in range(len(panels[0][1])):
        images=[]
        for col,(cap,actual,points,decision,predicted) in enumerate(panels):
            ok,frame=cap.read()
            assert ok
            canvas=np.zeros((392,320,3),np.uint8)
            canvas[:320]=frame[:320]
            cv2.circle(canvas,tuple(points[i].round().astype(int)),6,(255,255,0),2)
            cv2.drawMarker(canvas,tuple(predicted[i].round().astype(int)),(0,255,255),cv2.MARKER_CROSS,14,2)
            title = ('Longer thighs','Longer torso')[col]
            for line,y in [(f'{title}    {i/50:.2f} s',340),(f"Model: {names[decision[i]]}",362),
                           (f"Simulation: {'above' if actual[i] else 'below'}",384)]:
                cv2.putText(canvas,line,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.56,(240,240,240),1,cv2.LINE_AA)
            images.append(canvas)
        enc.stdin.write(np.hstack(images).tobytes())
    enc.stdin.close()
    assert enc.wait()==0
for panel in panels:
    panel[0].release()
