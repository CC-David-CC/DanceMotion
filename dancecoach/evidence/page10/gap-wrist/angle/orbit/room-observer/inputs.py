import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

here=Path(__file__).resolve().parent
for take in ('right912small','wave914small'):
    for condition in ('green','room'):
        records=json.loads((here/take/f'{condition}.json').read_text())
        views=[]
        for v in ('front','oblique'):
            images=[]
            for r in records:
                if r['view']!=v:continue
                p=here/take/condition/v/f"frame-{r['tick']+1:04d}.jpg"
                assert hashlib.sha256(p.read_bytes()).hexdigest()==r['jpeg_sha256']
                im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
                images.append(cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA))
            views.append(images)
        np.savez_compressed(here/f'input-{take}-{condition}.npz',x=np.asarray(views))
