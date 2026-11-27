"""Composite independently segmented public performers with recorded pixel ownership."""
import json
from pathlib import Path
import sys

import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image

source,out,model=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                                   num_poses=1,output_segmentation_masks=True)
rows=[]
with vision.PoseLandmarker.create_from_options(opts) as estimator:
    for i,path in enumerate(sorted(source.glob('*.jpg'))):
        frames=np.array(Image.open(path))
        rgb=np.full_like(frames,[70,73,77])
        owners=np.zeros(rgb.shape[:2],dtype=np.uint8)
        offset=round(240*i/29)
        for person,x in [(1,offset),(2,240-offset)]:
            tile=np.ascontiguousarray(frames[:,(person-1)*240:person*240])
            result=estimator.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=tile))
            if not result.segmentation_masks: raise ValueError((path,person))
            alpha=result.segmentation_masks[0].numpy_view().reshape(tile.shape[:2]).copy().clip(0,1)
            patch=rgb[:,x:x+240]
            patch[:]=np.rint(tile*alpha[:,:,None]+patch*(1-alpha[:,:,None]))
            owner=owners[:,x:x+240]
            owner[alpha>.05]=0
            owner[alpha>.95]=person
        Image.fromarray(rgb).save(out/path.name,quality=85)
        Image.fromarray(owners).save(out/(path.stem+'.png'))
        rows.append(dict(frame=i+1,jacks_x=offset,plie_x=240-offset,
                         visible_interior_pixels=[int((owners==p).sum()) for p in (1,2)]))
(out/'layout.json').write_text(json.dumps(rows,indent=2)+'\n')
