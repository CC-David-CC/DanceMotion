"""Compose two actual MuJoCo displacements using only constant yaw and translation."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'travel-scenes/travel-two'
out.mkdir(exist_ok=True,parents=True)
bank=root.parent/'standing-set'
sources=[
'candidates/open-arms-261125650/standing-controller-50hz-d675-arms1.75x-arm-gravity-body0.9-arm1.05-thigh1.1-shin1.0-torso1.0-scaled-gains-reach-aware-ankles-quadratic-lean/motion.npz',
'frozen-bank-01/right-wave-261125714/diagnostics/tempo-0.7/standing-controller-50hz-d450-arm-gravity-body0.9-arm1.05-scaled-gains-reach-aware-ankles/motion.npz']
tracks=[];poses=[]
for i,source in enumerate(sources):
    path=bank/source
    with np.load(path) as data:
        p=data['positions_y_up']
        t=data['time_s']
        assert 'realized_qpos' in data and np.allclose(np.diff(t),.02)
    delta=p[100:,0][:,[0,2]]-p[:-100,0][:,[0,2]]
    start=int(np.argmax(np.linalg.norm(delta,axis=1)))
    p=p[start:start+101]
    x,z=delta[start]/np.linalg.norm(delta[start])*(1 if i==0 else -1)
    rot=np.array([[x,0,z],[0,1,0],[-z,0,x]])
    assert np.isclose(np.linalg.det(rot),1)
    q=p@rot.T
    shift=np.array([-q[49,0,0],0,(i-.5)*1.65-q[49,0,2]])
    poses.append(q+shift)
    tracks.append(dict(id=f'dancer_{i+1:03}',source=source,source_start_tick=start,source_start_s=float(t[start]),
                       realized_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rotation=rot.tolist(),
                       translation_m=shift.tolist(),horizontal_travel_m=float(np.linalg.norm(delta[start]))))
world=np.stack(poses,axis=1)
assert np.min(np.linalg.norm(world[:,0,0]-world[:,1,0],axis=1))>1
np.savez_compressed(out/'world-motion.npz',positions_y_up=world,time_s=np.arange(101)/50)
(out/'scene.json').write_text(json.dumps(dict(fps=50,frames=101,tracks=tracks,world_sha256=hashlib.sha256((out/'world-motion.npz').read_bytes()).hexdigest()),indent=2)+'\n')
print([t['horizontal_travel_m'] for t in tracks])
