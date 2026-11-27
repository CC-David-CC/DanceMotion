"""Compile only the unmarked RGB pairs and supplied calibration for browser tracking."""
from pathlib import Path
import json
import shutil
import cv2
import numpy as np

here=Path(__file__).resolve().parent
site=here.parents[6]/'site/10/wrist-track'
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
dis.setFinestScale(0)
yy,xx=np.mgrid[:320,:320].astype(np.float32)
for take in ('right912small','wave914small'):
    rig=json.loads((here.parents[1]/take/'cameras.json').read_text())
    rows=[]
    for i in range(0,len(rig['time_s']),10):
        views=[]
        for view in ('front','oblique'):
            c=rig['views'][view]
            ext=np.asarray(c['world_to_camera'])
            ext=np.diag([1.,-1.,-1.,1.])@(ext[i] if ext.ndim==3 else ext)
            views.append(ext)
        rel=views[1]@np.linalg.inv(views[0])
        rows.append(dict(tick=i,r=rel[:3,:3].tolist(),t=(rel[:3,3]*1000).tolist()))
    for v in ('front','oblique'):
        folder=site/take/v
        folder.mkdir(parents=True,exist_ok=True)
        prev=None
        for row in rows:
            tick=row['tick']
            src=here.parent/take/'room'/v/f'frame-{tick+1:04d}.jpg'
            shutil.copyfile(src,folder/f'{tick}.jpg')
            im=cv2.imread(str(src),cv2.IMREAD_GRAYSCALE)
            if prev is not None:
                f=dis.calc(prev,im,None)
                back=dis.calc(im,prev,None)
                rx=xx+f[:,:,0];ry=yy+f[:,:,1]
                reverse=cv2.remap(back,rx,ry,cv2.INTER_LINEAR)
                err=np.linalg.norm(f+reverse,axis=2)
                valid=(rx>=0)&(rx<319)&(ry>=0)&(ry<319)&(np.abs(f).max(axis=2)<63)
                # RGB = signed dx,dy in half-pixels and round-trip error in tenths of a pixel.
                data=np.dstack([np.rint(f[:,:,0]*2)+128,np.rint(f[:,:,1]*2)+128,np.where(valid,np.rint(err*10),255)])
                assert cv2.imwrite(str(folder/f'{tick}.png'),np.uint8(np.clip(data,0,255))[:,:,::-1])
            prev=im
    k=[]
    for v in ('front','oblique'):
        c=rig['views'][v];p=np.array(c['projection'])
        assert c['resolution']==[320,320] and not p[0,2] and not p[1,2]
        k.append([[p[0,0]*160,0,160],[0,p[1,1]*160,160],[0,0,1]])
    (site/take/'rig.json').write_text(json.dumps(dict(k=k,rows=rows),separators=(',',':'))+'\n')
