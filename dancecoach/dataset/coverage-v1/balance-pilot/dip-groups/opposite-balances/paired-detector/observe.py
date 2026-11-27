import json
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision
options=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path='/model.task'),num_poses=2)
rows=[]
with vision.PoseLandmarker.create_from_options(options) as detector:
    for path in sorted(Path('/frames').glob('*/*.png')):
        image=mp.Image.create_from_file(str(path))
        poses=detector.detect(image).pose_landmarks
        rows.append(dict(stream=path.parent.name,tick=int(path.stem),poses=[
            [[p.x*image.width,p.y*image.height,min(p.visibility,p.presence)] for p in pose] for pose in poses]))
print(json.dumps(rows,allow_nan=False))
