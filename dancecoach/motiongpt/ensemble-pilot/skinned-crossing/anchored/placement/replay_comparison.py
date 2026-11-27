"""Show both second-camera placements with geometric occlusion and observer verdict at the same instant."""
from pathlib import Path
import subprocess,json
import cv2,numpy as np
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
for case in ['wave','stand']:
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x480',
        '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(here/(case+'-comparison.mp4'))],stdin=subprocess.PIPE)
    panes={}
    for label,folder in [('Original moving camera',here.parent),('Stationary diagonal camera',here)]:
        scored=read(folder/'scored.json')
        vis={(r['tick'],r['subject']):r for r in read(folder/'visibility.json')[case] if r['view']=='orbit'}
        panes[label]=folder,scored,vis
    for t in range(101):
        images=[]
        for label,(folder,scored,vis) in panes.items():
            img=cv2.imread(str(folder/case/'orbit'/f'{t:04d}.png'))
            ok=[r['track'] for r in scored if r['case']==case and r['tick']==t and r['outcome']=='correct']
            texts=[f'{label}   {t/50:.2f} s','Verified stereo tracks: '+(', '.join(ok) if ok else 'none')]
            if (t,0) in vis:
                blocked=sum(i==1 for i in vis[t,0]['first_surface'])
                texts.append(f'Left-raise dancer: {blocked}/4 torso landmarks blocked by partner')
            for i,text in enumerate(texts):
                cv2.rectangle(img,(0,22*i),(639,22*(i+1)),(24,24,24),-1)
                cv2.putText(img,text,(7,22*i+16),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
            images.append(img)
        proc.stdin.write(np.hstack(images).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
