"""Infer two ankles from isolated RGB frames and the declared camera slot."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
bank=np.load('/ankles.npz')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--track',action='store_true')
track=parser.parse_args().track
# Standing silhouette heights in the first arm-raise training image, in pixels.
training_height={'front':266,'oblique':245}
previous={}
template_cache={}
rows=[]
for path in sorted(Path('/frames').glob('*/*.png')):
    stream=path.parent.name
    cam={'A':'front','B':'oblique','C':'front','D':'oblique'}[stream]
    image=cv2.imread(str(path))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    yy,xx=np.nonzero(image.max(axis=2)>8)
    ankles=[None,None]
    if len(xx) and yy.max()>yy.min():
        height=yy.max()-yy.min()
        base=np.array([np.median(xx[yy>yy.min()+.7*height]),yy.max()])
        for j in range(2):
            templates=bank[f'{cam}{j}']
            if track:
                key=(stream,j)
                if key not in template_cache:
                    size=max(3,2*round((templates.shape[1]//2)*height/training_height[cam])+1)
                    template_cache[key]=[cv2.resize(p,(size,size)) for p in templates]
                templates=template_cache[key]
            radius=templates[0].shape[0]//2
            prior=base+height*bank[f'{cam}{j}_offset']
            extent=int(np.ceil(.18*height))
            x0,y0=np.maximum(0,np.floor(prior-extent-radius).astype(int))
            x1,y1=np.minimum(image.shape[1::-1],np.ceil(prior+extent+radius+1).astype(int))
            roi=image[y0:y1,x0:x1]
            if min(roi.shape[:2])<2*radius+1:
                continue
            similarity=np.maximum.reduce([cv2.matchTemplate(roi,p,cv2.TM_CCORR_NORMED) for p in templates])
            y,x=np.indices(similarity.shape)
            x+=x0+radius
            y+=y0+radius
            score=similarity-.18*((x-prior[0])**2+(y-prior[1])**2)/extent**2
            if track and stream in previous:
                old_gray,old_ankles=previous[stream]
                if old_ankles[j] is not None:
                    start=np.float32([[old_ankles[j]]])
                    end,ok,_=cv2.calcOpticalFlowPyrLK(old_gray,gray,start,None)
                    back,back_ok,_=cv2.calcOpticalFlowPyrLK(gray,old_gray,end,None)
                    if ok.item() and back_ok.item() and np.linalg.norm(start-back)<1.5:
                        dx=x-end[0,0,0]
                        dy=y-end[0,0,1]
                        score-=0.22*np.minimum(1,(dx**2+dy**2)/max(4,.035*height)**2)
            best=np.unravel_index(score.argmax(),score.shape)
            if similarity[best]>=.7:
                ankles[j]=[int(x[best]),int(y[best])]
    if track:
        previous[stream]=(gray,ankles)
    rows.append(dict(stream=stream,frame=int(path.stem),ankles=ankles))
print(json.dumps(dict(temporal_tracking=track,observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_sha256=hashlib.sha256(Path('/ankles.npz').read_bytes()).hexdigest(),records=rows)))
