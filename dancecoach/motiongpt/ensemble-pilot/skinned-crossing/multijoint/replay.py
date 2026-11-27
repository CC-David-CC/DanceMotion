"""Replay the scored novel camera crossing, including intervals without a qualified match."""
import json,subprocess
from pathlib import Path
import cv2,numpy as np
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
rows=[r for r in read(here/'scored.json') if r['case']=='orbit' and r['accepted']]
points={(r['view'],r['tick']):r['poses'] for r in read(here/'carry/predictions.json')['rows'] if r['case']=='orbit'}
enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x480','-r','50','-i','-',
                      '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(here/'orbit-evaluation.mp4')],stdin=subprocess.PIPE)
for t in range(101):
    panes=[]
    for i,v in enumerate(['front','orbit']):
        pane=cv2.imread(str(here/'orbit'/v/f'{t:04d}.png'))
        cv2.putText(pane,f'{v} camera   {t/50:.2f} s',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        selected=[r for r in rows if r['tick']==t]
        for n,r in enumerate(selected,1):
            color=(130,255,130) if r['outcome']=='same' else (80,190,255)
            pose=points[v,t][r['pair'][i]]['points']
            for j in r['joints']:cv2.circle(pane,np.rint(pose[j]).astype(int),4,color,2)
            cv2.putText(pane,f"Pair {n}: {r['outcome']}",(8,24+25*n),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        if not selected:cv2.putText(pane,'No accepted pair',(8,49),cv2.FONT_HERSHEY_SIMPLEX,.6,(220,220,220),1)
        panes.append(pane)
    enc.stdin.write(np.hstack(panes).tobytes())
enc.stdin.close()
assert enc.wait()==0
