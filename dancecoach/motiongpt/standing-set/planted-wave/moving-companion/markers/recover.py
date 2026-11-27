"""Recover camera extrinsics independently per RGB frame using surveyed ArUco corners and supplied intrinsics."""
from pathlib import Path
import sys
import json
import cv2
import numpy as np

out=Path(__file__).resolve().parent
layout=json.loads((out/'layout.json').read_text())
k=np.array(json.loads((out/'intrinsics.json').read_text()),dtype=float)
settings=cv2.aruco.DetectorParameters()
settings.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),settings)
rows=[]
if '--mesh' in sys.argv:
    out=out/'mesh'
    images=(out/'rgb/wave/moving').glob('*.png')
else:
    images=(out/'rgb').glob('moving-*.png')
for path in sorted(images):
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    corners,ids,_=detector.detectMarkers(image)
    points=[]; pixels=[]; used=[]
    for quad,tag in zip(corners,[] if ids is None else ids.flatten(),strict=True):
        if str(tag) in layout:
            used.append(int(tag))
            points.extend(layout[str(tag)]['corners'])
            pixels.extend(quad.reshape(4,2)+.5)
    pose=None
    if len(used)>=2:
        world=np.asarray(points,float)
        uv=np.asarray(pixels,float)
        ok,r,t,inliers=cv2.solvePnPRansac(world,uv,k,None,iterationsCount=100,reprojectionError=2.,flags=cv2.SOLVEPNP_EPNP)
        if ok and len(inliers)>=8:
            idx=inliers.flatten()
            r,t=cv2.solvePnPRefineLM(world[idx],uv[idx],k,None,r,t)
            mat=np.eye(4)
            mat[:3,:3]=cv2.Rodrigues(r)[0]
            mat[:3,3]=t.flatten()
            if np.all(world@mat[2,:3]+mat[2,3]>0):
                pose=mat.tolist()
    rows.append(dict(tick=int(path.stem.split('-')[-1]),detected_ids=used,world_to_camera_cv=pose))
assert len(rows)==457
(out/'recovered.json').write_text(json.dumps(rows)+'\n')
print('Recovered',sum(r['world_to_camera_cv'] is not None for r in rows),'of',len(rows))
