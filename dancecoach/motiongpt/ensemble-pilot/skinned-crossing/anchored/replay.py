"""Make held-out reference judgments explicit while displaying frozen track names."""
from pathlib import Path
import json,subprocess,sys
import cv2,numpy as np
here=Path(__file__).resolve().parent
placement='--placement' in sys.argv
if placement:here=here/'placement'
def read(p):return json.loads(p.read_text())
obs={(r['case'],r['tick']):r for r in read(here/'frozen.json')}
scores={(r['case'],r['tick'],r['track']):r['outcome'] for r in read(here/'scored.json')}
boxes={(r['case'],r['tick'],r['view']):r['boxes'] for r in read(here/'carry/boxes.json')}
for case in ['wave','stand']:
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x480',
        '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(here/(case+'.mp4'))],stdin=subprocess.PIPE)
    for t in range(101):
        row=obs[case,t]
        panels=[]
        for v in ['front','orbit']:
            img=cv2.imread(str(here/case/v/f'{t:04d}.png'))
            cv2.putText(img,f'{"diagonal" if placement and v=="orbit" else v} camera   {t/50:.2f} s',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
            for n,k in enumerate(['A','B']):
                i=row['matched'].get(k)
                outcome=scores.get((case,t,k))
                status={'correct':'verified in both views','wrong':'wrong dancer','unresolved':'identity unresolved'}.get(outcome,
                    'fixed view only' if i is not None else 'no track observation')
                color=(255,230,120) if k=='A' else (170,185,255)
                if i is not None and v=='orbit':
                    i=next((p['pair'][1] for p in row['stereo'] if p['accepted'] and p['pair'][0]==i),None)
                if i is not None:
                    x,y,w,h=np.rint(boxes[case,t,v][i]).astype(int)
                    cv2.rectangle(img,(x,y),(x+w,y+h),color,2)
                    cv2.putText(img,k,(x,y+16),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
                cv2.putText(img,f'{k}  {status}',(8,48+n*22),cv2.FONT_HERSHEY_SIMPLEX,.52,color,1,cv2.LINE_AA)
            panels.append(img)
        proc.stdin.write(np.hstack(panels).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
