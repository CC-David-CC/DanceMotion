import json,shutil
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
for case in ['travel','orbit']:
    src=here.parent/case
    out=here/case
    out.mkdir(exist_ok=True)
    shutil.copyfile(src/'mesh.npz',out/'mesh.npz')
    with np.load(src/'mesh.npz') as data:
        xyz=data['xyz']
    center=(xyz.max(axis=(0,1,2))+xyz.min(axis=(0,1,2)))/2
    config=json.loads((src/'scene.json').read_text())
    shots=config['shots']
    matrices={(s['view'],s['tick']):np.array(s['world_to_camera_cv']) for s in shots}
    targets={v:[] for v in ('front','orbit')}
    for s in shots:
        v,t=s['view'],s['tick']
        source=matrices[v,t if v=='front' else len(xyz)-1-t]
        eye=np.linalg.inv(source)[:3,3]-center
        angle=np.radians(18 if v=='front' else -12)
        c,k=np.cos(angle),np.sin(angle)
        eye=center+np.array([c*eye[0]-k*eye[1],k*eye[0]+c*eye[1],eye[2]+(.18 if v=='front' else .12)])
        forward=center-eye;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
        rot=np.stack([right,np.cross(forward,right),forward])
        matrix=np.eye(4);matrix[:3,:3]=rot;matrix[:3,3]=-rot@eye
        s['world_to_camera_cv']=matrix.tolist()
        uv=(xyz[t]@rot.T+matrix[:3,3])@np.array(s['K']).T
        targets[v].append(uv[:,:,:2]/uv[:,:,2:])
    for v,arr in targets.items():np.save(out/(v+'-targets.npy'),arr)
    (out/'scene.json').write_text(json.dumps(config))
