"""Take the highest-scoring native person box and place it in a 320px square field."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

here = Path(__file__).resolve().parent
rows = json.loads((here/"detections.json").read_text())["rows"]
for take in sorted({r["take"] for r in rows}):
    for room in ("tile","wood","speckled"):
        images,transforms = [],[]
        for view in ("front","oblique"):
            selected = sorted((r for r in rows if (r["take"],r["appearance"],r["view"])==(take,room,view)),key=lambda r:r["tick"])
            frames,affines = [],[]
            for r in selected:
                path = here/"inputs"/take/room/view/f"frame-{r['tick']+1:04}.jpg"
                assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
                im = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                if r["native"]:
                    x0,y0,x1,y1 = max(r["native"],key=lambda d:d["person_score"])["box"]
                    scale = 244/max(x1-x0,y1-y0)
                    dx,dy = 159.5-scale*(x0+x1)/2,159.5-scale*(y0+y1)/2
                    matrix = np.array([[scale,0,dx],[0,scale,dy]])
                    im = cv2.warpAffine(im,matrix,(320,320),borderMode=cv2.BORDER_REPLICATE)
                    affines.append([scale,dx,dy])
                else:
                    affines.append([np.nan]*3)
                frames.append(cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA))
            images.append(frames)
            transforms.append(affines)
        np.savez_compressed(here/f"input-{take}-{room}.npz",x=images)
        np.savez_compressed(here/f"transform-{take}-{room}.npz",affine=transforms)
