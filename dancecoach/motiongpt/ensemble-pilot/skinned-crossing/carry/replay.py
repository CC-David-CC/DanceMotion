"""Draw scored stereo pairs on the two observed images for the development replays."""
import subprocess,sys,json
from pathlib import Path
import cv2,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from pair import read,root,poses
from reference_assignment import reference_assignment

views=['front','orbit']
predictions=poses(here)
pairs={(r['case'],r['tick']):r['pairs'] for r in read(here/'pairs.json')}
origins={(r['case'],r['tick'],r['view']):r['origins'] for r in read(here/'boxes.json')}
for case,scene in [('travel','travel-scenes/travel-two'),('orbit','crossing-scenes/orbit-two')]:
    names=read(root/scene/'blender-shared/report.json')['joints']
    truth={v:np.load(here.parent/case/(v+'-targets.npy')) for v in views}
    encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x480',
        '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(here/(case+'.mp4'))],stdin=subprocess.PIPE)
    mixed_ticks=[]
    for t in range(101):
        images=[];ids={}
        for v in views:
            key=case,t,v
            images.append(cv2.imread(str(here.parent/case/v/f'{t:04d}.png')))
            ids[v],_=reference_assignment(predictions[key],truth[v][t],names)
        for n,(i,j) in enumerate(pairs[case,t],1):
            a,b=ids['front'].get(i),ids['orbit'].get(j)
            state='unresolved' if None in (a,b) else 'match' if a==b else 'different dancers'
            if state=='different dancers':mixed_ticks.append(t)
            color={'unresolved':(100,215,255),'match':(135,255,130),'different dancers':(100,110,255)}[state]
            for view,k,img in zip(views,[i,j],images,strict=True):
                key=case,t,view
                points=np.array(list(predictions[key][k].values())).round().astype(int)
                for point in points:cv2.circle(img,point,4,color,2)
                x,y=points.mean(axis=0).astype(int)
                cv2.putText(img,str(n),(x+5,y),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2,cv2.LINE_AA)
                age=t-origins[key][k][0]
                label=f'{n}  {state}  |  '+(f'crop carried {age} frames' if age else 'fresh detection')
                cv2.rectangle(img,(0,25*(n-1)),(430,25*n),(25,25,25),-1)
                cv2.putText(img,label,(6,25*n-6),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
        encoder.stdin.write(np.hstack(images).tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
    (here/(case+'-mixed.json')).write_text(json.dumps(mixed_ticks)+'\n')
