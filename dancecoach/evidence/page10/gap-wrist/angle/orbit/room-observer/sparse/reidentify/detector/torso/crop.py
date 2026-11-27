"""RGB-only crop diagnostic for single figures on the two flat stages."""
from pathlib import Path
from PIL import Image
import hashlib,json
import numpy as np
import cv2

here=Path(__file__).resolve().parent
rows=[]
for path in sorted((here/'inputs').glob('*/*/*/*.jpg')):
    src=np.asarray(Image.open(path).convert('RGB'))
    border=np.concatenate([src[0],src[-1],src[:,0],src[:,-1]])
    bg=np.median(border,axis=0)
    mask=(np.max(np.abs(src-bg),axis=2)>30).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask)
    if n>1:
        x,y,w,h,area=stats[1:][stats[1:,4].argmax()]
    if n<=1 or area<100:x,y,w,h=0,0,320,320
    side=int(min(320,max(96,np.ceil(1.35*max(w,h)))))
    x=int(np.clip(x+w/2-side/2,0,320-side));y=int(np.clip(y+h/2-side/2,0,320-side))
    relative=path.relative_to(here/'inputs')
    dest=here/'crop/inputs'/relative
    dest.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(src[y:y+side,x:x+side]).resize((320,320),Image.Resampling.BILINEAR).save(dest,quality=88)
    rows.append(dict(path=str(relative),x=x,y=y,side=side,original=hashlib.sha256(path.read_bytes()).hexdigest()))
(here/'crop/rectangles.json').write_text(json.dumps(rows,indent=1)+'\n')
