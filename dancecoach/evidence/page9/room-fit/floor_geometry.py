"""Evaluate working distance for a 25 mm floor board in the known 80 mm rig."""
import json
from pathlib import Path
import numpy as np
import cv2
import base64
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'observer/calibration'))
from stereo_board import observe_pair,solve
fit=solve(sorted((here.parent/'board-calibration').glob('pair-*.json')),25)
k=np.array(fit['intrinsics']);d=np.array(fit['distortion'])
R=np.array(fit['camera1_to_camera2_rotation']);t=np.array(fit['camera1_to_camera2_translation_mm'])
target=cv2.imread(str(here.parents[2]/'site/9/live/calibration-board.png'),0)
plane=np.float32([[0,0,0],[175,0,0],[175,125,0],[0,125,0]])
tile=np.float32([[60,60],[1460,60],[1460,1060],[60,1060]])
actual=np.float64([[525,0,240],[0,520,180],[0,0,1]])
out=[]
for z in (350,400,485,550,900,1000):
    for rot in ([-.25,0,0],[-.65,0,0],[.16,-.17,.08]):
        angle=np.array(rot)
        origin=np.array([-26.,-63.,z])
        cams=[]
        for i in (0,1):
            xy=cv2.projectPoints(plane,angle,origin-[i*80,0,0],actual,None)[0].reshape(4,2)
            img=cv2.warpPerspective(target,cv2.getPerspectiveTransform(tile,xy),(480,360),borderValue=170)
            cams.append(dict(camera=i+1,frame=1,error_ms=0,draw_ms=0,jpeg='x,'+base64.b64encode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,85])[1]).decode()))
        result=dict(origin=origin.tolist(),rotation=rot)
        out.append(result)
        try:row=observe_pair(dict(format='dancecoach-calibration-pair-v1',room='diagnostic',cameras=cams),'new')
        except ValueError:result['detected']=False;continue
        ids=np.array(row['ids']);rays=[cv2.undistortPoints(np.array(x).reshape(-1,1,2),K,D).reshape(-1,2).T for x,K,D in zip(row['xy'],k,d)]
        h=cv2.triangulatePoints(np.eye(3,4),np.column_stack((R,t)),*rays);xyz=(h[:3]/h[3]).T
        grid=np.array([ids%6,ids//6]).T
        mask=np.abs(grid[:,None]-grid).sum(axis=2)==1
        edges=np.linalg.norm(xyz[:,None]-xyz,axis=2)[mask]
        coeff=np.linalg.lstsq(np.column_stack([grid,np.ones(len(grid))]),xyz,rcond=None)[0]
        n=np.cross(*coeff[:2]);n/=np.linalg.norm(n);n*=np.sign(-n@xyz.mean(0))
        result.update(detected=True,corners=len(ids),edge_error_mm=float(np.abs(edges-25).mean()),plane_rms_mm=float(np.sqrt(np.mean(((xyz-xyz.mean(0))@n)**2))))
        print(z,rot,round(result['edge_error_mm'],2),round(result['plane_rms_mm'],2))
(here/'floor-geometry.json').write_text(json.dumps(out,indent=2)+'\n')
