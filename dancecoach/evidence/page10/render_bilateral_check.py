"""Render the held-out open-arms comparison with both predicted and reference wrists."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from bilateral_tracker import cameras, folder, project, root, truth

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=folder/'results.json')
parser.add_argument('--output',type=Path,default=folder/'open-arms-wrist-check.mp4')
args = parser.parse_args()
rows = json.loads(args.results.read_text())['trials']
panels = []
for name in ('open-2','open-3'):
    row = rows[name]
    camera = cameras(root/row['camera'])['front']
    reference = project(truth(root/row['trial']),camera)[:,[2,5]]
    with np.load(args.results.parent/row['prediction']) as data:
        estimated = data['front'][:,[2,5]]
    panels.append((cv2.VideoCapture(str(root/row['media'])),reference,estimated))
output = args.output
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x366','-r','50',
                       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE) as encoder:
    for i in range(len(panels[0][1])):
        canvas = np.zeros((366,640,3), np.uint8)
        for col,(video,ref,est) in enumerate(panels):
            ok,image = video.read()
            assert ok
            panel = image[:320].copy()
            for target, prediction in zip(ref[i],est[i]):
                cv2.circle(panel,tuple(target.round().astype(int)),6,(255,255,0),2)
                cv2.drawMarker(panel,tuple(prediction.round().astype(int)),(0,255,255),cv2.MARKER_CROSS,14,2)
            canvas[:320,320*col:320*(col+1)] = panel
        for label,y in [('Longer thighs                                  Longer torso',339),
                        (f'{i/50:.2f} s     Front camera     Ring: simulated wrist     Cross: RGB estimate',359)]:
            cv2.putText(canvas,label,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1,cv2.LINE_AA)
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
for video,_,_ in panels:
    video.release()
