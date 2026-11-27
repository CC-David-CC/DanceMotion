"""Score an optional second detection pass on paired moving clips and single-person controls."""
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from PIL import Image
from mediapipe.tasks.python import vision
import mediapipe as mp

root=Path(sys.argv[1])
sys.path.insert(0,str(root/'observer/live-pose'))
from serve import arm_candidates,search_second

opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=sys.argv[2]),num_poses=2)
rows=[]
with vision.PoseLandmarker.create_from_options(opts) as model:
    for path in sorted((root/'evidence/page9/moving-pair').glob('*.jpg')):
        frame=np.array(Image.open(path))
        for mode in ('pair','left only','right only','left centered','right centered'):
            image=frame.copy()
            if mode!='pair':
                x=0 if mode.startswith('left') else 240
                dest=120 if mode.endswith('centered') else x
                image[:]=0
                image[:,dest:dest+240]=frame[:,x:x+240]
            started=perf_counter()
            poses=arm_candidates(model,image)
            first_ms=1000*(perf_counter()-started)
            second=None
            if len(poses)==1:
                second=search_second(model,image,poses[0])
            candidates=poses+([second] if second else [])
            panels=[int(sum(p[k][0] for k in ('left_shoulder','right_shoulder'))>=1)
                    if 'left_shoulder' in p and 'right_shoulder' in p else None for p in candidates]
            rows.append(dict(frame=path.name,mode=mode,initial=len(poses),extended=len(candidates),
                             panels=panels,candidates=candidates,full_ms=first_ms,total_ms=1000*(perf_counter()-started)))
Path(sys.argv[3]).write_text(json.dumps(rows,indent=2)+'\n')
