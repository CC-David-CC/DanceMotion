from pathlib import Path
import json,os
import numpy as np
here=Path(__file__).resolve().parent
eye=np.array([2.6,3.1,1.55])
forward=np.array([0,0,.95])-eye;forward/=np.linalg.norm(forward)
right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
rot=np.stack([right,np.cross(forward,right),forward])
matrix=np.eye(4);matrix[:3,:3]=rot;matrix[:3,3]=-rot@eye
cal=[]
for case in ['wave','stand']:
    src=here.parent/case;out=here/case;out.mkdir(exist_ok=True)
    for name in ('mesh.npz','front-targets.npy'):
        if not (out/name).exists():os.link(src/name,out/name)
    cfg=json.loads((src/'scene.json').read_text())
    with np.load(src/'mesh.npz') as f:xyz=f['xyz']
    cams={};uv=[]
    for shot in cfg['shots']:
        t,v=shot['tick'],shot['view']
        if v=='orbit':shot['world_to_camera_cv']=matrix.tolist()
        cam=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
        cams[v,t]=cam.tolist()
        if v=='orbit':
            q=xyz[t]@cam[:,:3].T+cam[:,3]
            uv.append(q[:,:,:2]/q[:,:,2:])
    np.save(out/'orbit-targets.npy',uv)
    (out/'scene.json').write_text(json.dumps(cfg))
    cal.extend(dict(case=case,tick=t,cameras=[cams[v,t] for v in ('front','orbit')]) for t in range(len(xyz)))
(here/'calibration.json').write_text(json.dumps(cal))
