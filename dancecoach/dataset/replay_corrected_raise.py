"""Show the full-rate RGB wrist tracks and the simulator projections side by side."""
from pathlib import Path
import argparse
import json
import subprocess

import cv2
import numpy as np

folder=Path(__file__).resolve().parent/'raise-471-projections'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--adaptive-patch',action='store_true')
if parser.parse_args().adaptive_patch:
    tracks=json.loads((folder/'wrist-patch-adaptive.json').read_text())['observations']
    rows=json.loads((folder/'wrist-patch-adaptive-scores.json').read_text())['rows']
    filename='adaptive-patch.mp4'
    method='patch track'
else:
    tracks=json.loads((folder/'corrected-flow.json').read_text())['observations']['rgb-50hz']
    rows=json.loads((folder/'corrected-flow-scores.json').read_text())['cases']['rgb-50hz']['rows']
    filename='corrected-track.mp4'
    method='optical flow'
scores={r['frame']:r for r in rows}
with np.load(folder/'arm-projections.npz') as data:
    expected={cam:data['pixels'][list(data['camera_ids']).index(cam),:,2] for cam in tracks}
dest=folder.parents[1]/'site/6/raise-viewpoints'/filename
with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x420',
                       '-r','50','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE) as process:
    for t in range(270):
        canvas=np.zeros((420,960,3),np.uint8)
        for i,(cam,rows) in enumerate(tracks.items()):
            src=folder/'rgb-50hz-samples'/cam
            frame=cv2.imread(str(src/f'frame-{t+1:04}.jpg'))
            native_width=640 if cam=='cam-0488' else 1280
            point=np.rint(expected[cam][t]*480/native_width).astype(int)
            cv2.circle(frame,point,6,(255,255,0),2)
            xy=rows[t]['xy']
            if xy is not None:cv2.drawMarker(frame,np.rint(xy).astype(int),(0,255,255),cv2.MARKER_CROSS,16,2)
            h=frame.shape[0]
            canvas[:h,480*i:480*(i+1)]=frame
            label=cam+('    track lost' if xy is None else '')
            cv2.putText(canvas,label,(480*i+8,382),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
        r=scores.get(t)
        state='initial mark' if not t else 'stereo unavailable' if not r or not r['accepted'] else f"3D wrist error {r['error_cm']:.1f} cm"
        cv2.putText(canvas,f'{t/50:.2f} s    Yellow: {method}    Cyan: simulated wrist    {state}',(8,407),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
        process.stdin.write(canvas.tobytes())
    process.stdin.close()
    assert process.wait()==0
