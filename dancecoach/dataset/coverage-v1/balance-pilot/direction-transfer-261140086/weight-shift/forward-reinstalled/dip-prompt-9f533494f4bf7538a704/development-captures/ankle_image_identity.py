"""Compare direct and swapped ankle assignments where both RGB landmarks are available."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
streams = {'A':'Fixed','B':'LowDolly','C':'Side'}
rows = []
with np.load(root/'261140086-0/mri-small/training.npz') as pack:
    room = pack['rooms'].tolist().index('studio')
    joints = [pack['joint_names'].tolist().index(side+'_ankle') for side in ('left','right')]
    for filename in ('mediapipe-ankles.json','side-ankles.json'):
        for row in json.loads((root/filename).read_text())['records']:
            if None in row['ankles']:
                continue
            camera = streams[row['stream']]
            c = pack['cameras'].tolist().index(camera)
            target = 6*pack['joints_rgb_px'][room,row['frame'],c,joints]
            detected = np.array(row['ankles'])
            direct = np.linalg.norm(detected-target,axis=1).sum()
            swapped = np.linalg.norm(detected-target[::-1],axis=1).sum()
            rows.append(dict(camera=camera,tick=row['frame'],separation_px=float(np.linalg.norm(target[1]-target[0])),
                             direct_sum_px=float(direct),swapped_sum_px=float(swapped)))
(root/'ankle-image-identity.json').write_text(json.dumps(rows,indent=2)+'\n')
