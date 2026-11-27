"""Causal crop proposals for detector interruptions."""
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
here=Path(__file__).resolve().parent

def iou(a,b):
    left=np.maximum(a[:2],b[:2]);right=np.minimum(a[:2]+a[2:],b[:2]+b[2:])
    shared=np.prod(np.maximum(0,right-left))
    return shared/(np.prod(a[2:])+np.prod(b[2:])-shared)

def move(before,after,box):
    x,y,w,h=box
    mask=np.zeros(before.shape,np.uint8)
    cv2.rectangle(mask,(round(x+.2*w),round(y+.2*h)),(round(x+.8*w),round(y+.8*h)),255,-1)
    start=cv2.goodFeaturesToTrack(before,80,.02,3,mask=mask)
    if start is None or len(start)<5:return None
    end,ok,_=cv2.calcOpticalFlowPyrLK(before,after,start,None)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(after,before,end,None)
    keep=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm(back-start,axis=2).ravel()<=1.5)
    if keep.sum()<5:return None
    delta=np.median((end-start)[keep,0,:],axis=0)
    if np.linalg.norm(delta)>15:return None
    new=box.copy()
    new[:2]=np.clip(new[:2]+delta,0,after.shape[::-1]-new[2:])
    return new

def run(records,images):
    prior={}
    output=[]
    for item in sorted(records,key=lambda r:(r['case'],r['view'],r['tick'])):
        key=item['case'],item['view']
        t=item['tick']
        path=images/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        frame=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        native=[(np.array(b,float),t,i) for i,b in enumerate(item['boxes'])]
        proposed=[]
        if key in prior:
            last,before,seeds=prior[key]
            assert last+1==t
            for box,stamp,index in seeds:
                if t-stamp>10:continue
                moved=move(before,frame,box)
                if moved is not None and all(iou(moved,b)<.35 for b,_,_ in native):
                    proposed.append((moved,stamp,index))
        retained=[p for i,p in enumerate(proposed) if all(i==j or iou(p[0],q[0])<.35 for j,q in enumerate(proposed))]
        seeds=native+retained
        prior[key]=t,frame,seeds
        output.append(dict(item,boxes=[b.tolist() for b,_,_ in seeds],origins=[[s,i] for _,s,i in seeds]))
    return output

if __name__=='__main__':
    cv2.setNumThreads(1)
    result=run(json.loads((here.parent/'boxes.json').read_text()),here.parent)
    (here/'boxes.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
