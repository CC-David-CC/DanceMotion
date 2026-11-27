"""Read only anonymous RGB frames and the frozen MediaPipe pose task inside the observer."""
import hashlib
import json
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks.python import vision

model=Path('/model.task')
options=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),num_poses=1)
rows=[]
with vision.PoseLandmarker.create_from_options(options) as observer:
    for path in sorted(Path('/frames').glob('*/*.png')):
        image=mp.Image.create_from_file(str(path))
        found=observer.detect(image).pose_landmarks
        ankles=[]
        for idx in (27,28):
            p=found[0][idx] if found else None
            ankles.append([p.x*image.width,p.y*image.height] if p and min(p.presence,p.visibility)>=.5
                          and 0<=p.x<=1 and 0<=p.y<=1 else None)
        rows.append(dict(stream=path.parent.name,frame=int(path.stem),ankles=ankles))
print(json.dumps(dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),version=mp.__version__,
                      method='Single-person full-frame IMAGE mode. Per ankle require presence and visibility >=0.5.',
                      records=rows),allow_nan=False))
