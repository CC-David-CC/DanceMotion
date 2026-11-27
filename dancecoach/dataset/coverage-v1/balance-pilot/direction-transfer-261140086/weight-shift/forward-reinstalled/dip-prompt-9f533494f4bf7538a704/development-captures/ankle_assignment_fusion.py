"""Choose the low-camera ankle assignment by reprojection of independent stereo estimates."""
from pathlib import Path
import json
import numpy as np
from stereo_lag import camera_rays, triangulate

root = Path(__file__).resolve().parent
records = {(r['frame'],r['stream']):r['ankles'] for file in ('mediapipe-ankles.json','side-ankles.json')
           for r in json.loads((root/file).read_text())['records']}
rows = []
with np.load(root/'261140086-0/mri-small/training.npz') as pack:
    room = pack['rooms'].tolist().index('studio')
    cams = [pack['cameras'].tolist().index(c) for c in ('Fixed','Side','LowDolly')]
    ankle = pack['joint_names'].tolist().index('left_ankle')
    for tick in range(0,501,10):
        inputs = [records[tick,s] for s in 'ACB']
        if any(None in pair for pair in inputs):
            continue
        points = np.array(inputs)
        cv = pack['cv'][room,tick,cams]
        K = pack['K'][room,tick,cams]
        anchors = []
        estimates = []
        for side in (0,1):
            o,d = camera_rays(points[:2,side],cv[:2],K[:2])
            xyz = triangulate(o[None],d[None],[0],[0],0,1)[0]
            uvw = K[2]@(cv[2,:,:3]@xyz+cv[2,:,3])
            anchors.append(uvw[:2]/uvw[2])
        costs = [np.linalg.norm(np.array(anchors)-p,axis=1).sum() for p in (points[2],points[2,::-1])]
        swap = int(costs[1]<costs[0])
        for candidate in (0,1):
            left = points[:,0].copy()
            left[2] = points[2,candidate]
            o,d = camera_rays(left,cv,K)
            planes = np.eye(3)-d[:,:,None]*d[:,None,:]
            estimates.append(np.linalg.solve(planes.sum(0),(planes@o[:,:,None]).sum(0)[:,0]))
        truth = pack['xyz'][tick,ankle]
        errors = 1000*np.linalg.norm(np.array(estimates)-truth,axis=1)
        rows.append(dict(tick=tick,swapped=bool(swap),original_mm=float(errors[0]),selected_mm=float(errors[swap])))
(root/'ankle-assignment-fusion.json').write_text(json.dumps(rows,indent=2)+'\n')
