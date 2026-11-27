from pathlib import Path
from PIL import Image
import cv2,numpy as np
import hashlib,json

here=Path(__file__).resolve().parent
root=here.parent/'inputs'
records=[]
for path in sorted(root.glob('*/*/*/*.jpg')):
    image=np.asarray(Image.open(path).convert('RGB'),dtype=float)
    background=np.median(image,axis=1,keepdims=True)
    mask=(np.max(abs(image-background),axis=2)>30).astype(np.uint8)
    count,_,stats,_=cv2.connectedComponentsWithStats(mask)
    box=None
    if count>1:
        x,y,w,h,area=stats[1:][stats[1:,4].argmax()]
        if area>=100:
            box=np.clip([x-.05*w,y-.05*h,x+1.05*w,y+1.05*h],0,320).tolist()
    records.append(dict(path=str(path.relative_to(root)),box=box,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(records)==96
(here/'boxes.json').write_text(json.dumps(records,indent=1)+'\n')
