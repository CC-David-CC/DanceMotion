"""Compose ten adjacent unmarked 50 Hz flows for each 5 Hz display interval."""
from pathlib import Path
import io
from PIL import Image
import cv2
import numpy as np

here=Path(__file__).resolve().parent
site=here.parents[6]/'site/10/wrist-track'
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
dis.setFinestScale(0)
cv2.setNumThreads(4)
yy,xx=np.mgrid[:320,:320].astype(np.float32)
grid=np.stack([xx,yy],axis=2)
def follow(pos,flow):
    return pos+cv2.remap(flow,pos[:,:,0],pos[:,:,1],cv2.INTER_LINEAR)
def image(path):
    # Same JPEG encode as the deployed observer, including intermediate ticks.
    buf=io.BytesIO()
    with Image.open(path) as im:im.save(buf,format='JPEG',quality=88)
    return cv2.imdecode(np.frombuffer(buf.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)

for take in ('right912small','wave914small'):
    for view in ('front','oblique'):
        src=here.parents[1]/take/'room/rgb'/view
        files=sorted(src.glob('*.png'))
        for i in range(0,len(files)-10,10):
            pos=grid.copy();reverse=[]
            valid=np.ones(xx.shape,dtype=bool)
            for j in range(i,i+10):
                if j==i:old=image(files[j])
                new=image(files[j+1])
                f=dis.calc(old,new,None);b=dis.calc(new,old,None)
                before=pos;pos=follow(pos,f)
                valid &= (pos.min(axis=2)>=0)&(pos.max(axis=2)<319)&(np.linalg.norm(follow(pos,b)-before,axis=2)<=2)
                reverse.append(b);old=new
            flow=pos-grid;back=pos
            for b in reversed(reverse):back=follow(back,b)
            err=np.linalg.norm(back-grid,axis=2)
            valid &= np.abs(flow).max(axis=2)<63
            rgb=np.dstack([np.rint(flow[:,:,0]*2)+128,np.rint(flow[:,:,1]*2)+128,np.where(valid,np.rint(err*10),255)])
            path=site/take/view/f'{i+10}-full.png'
            assert cv2.imwrite(str(path),np.uint8(np.clip(rgb,0,255))[:,:,::-1])
