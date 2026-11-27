"""Estimate moving-camera extrinsics from surveyed magenta markers and supplied intrinsics."""
from pathlib import Path
import json
import cv2
import numpy as np

root=Path(__file__).resolve().parent/'fixed-oblique'
survey=json.loads((root/'survey.json').read_text())
points=np.array(survey['points'])
fx=survey['focal_px']
cx,cy=survey['principal_point']
K=np.array([[fx,0,cx],[0,fx,cy],[0,0,1]])
estimates={}
for frame in sorted(root.glob('frame-*.png')):
    b,g,r=cv2.split(cv2.imread(str(frame)).astype(float))
    mask=((r-g>35)&(b-g>35)).astype('uint8')
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    dots=centers[1:][stats[1:,4]>=4]
    if len(dots)!=6:
        continue
    dots=dots[np.argsort(dots[:,0])]
    pixels=np.vstack([group[np.argsort(group[:,1])] for group in (dots[:3],dots[3:])])
    ok,rv,t=cv2.solvePnP(points,pixels,K,None)
    if ok:
        rot=cv2.Rodrigues(rv)[0]
        pose=np.eye(4)
        pose[:3,:3]=rot.T@np.diag([1,-1,-1])
        pose[:3,3]=(-rot.T@t).ravel()
        estimates[frame.stem]=pose.tolist()
(root/'estimated-poses.json').write_text(json.dumps(estimates))
