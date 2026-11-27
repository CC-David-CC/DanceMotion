"""Render the same held-out physics states from studio and low/high stationary rigs."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'motiongpt/standing-set/clearance-bank'))
from capture import capture,template

folder=root/'dataset/wrist-patch-refiner/held-out-wave-482'
folder.mkdir(exist_ok=True)
model=folder.parent/'mixed-mirrored/model.npz'
source=root/'motiongpt/standing-set/candidates/right-wave-261125482/standing-controller-50hz-d450/motion.npz'
protocol=dict(weights_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
              motion_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              camera_centers_m=[[2.8,-3.6,.55],[-3.4,-2.1,2.8]],look_at_m=[0,0,1.0],
              samples=12,confidence=.2,maximum_reprojection_px=3,maximum_wrist_error_cm=5)
path=folder/'protocol.json'
if path.exists():
    assert json.loads(path.read_text())==protocol
else:
    path.write_text(json.dumps(protocol,indent=2)+'\n')
for layout in ('studio','low-high'):
    shots=[]
    for view,center in zip(('front','orbit'),protocol['camera_centers_m']):
        shot=next(s for s in template['shots'] if s['view']==view).copy()
        if layout=='low-high':
            forward=np.array(protocol['look_at_m'])-center
            forward/=np.linalg.norm(forward)
            right=np.cross(forward,[0,0,1])
            right/=np.linalg.norm(right)
            rotation=np.stack([right,np.cross(forward,right),forward])
            transform=np.eye(4)
            transform[:3,:3]=rotation
            transform[:3,3]=-rotation@center
            shot['world_to_camera_cv']=transform.tolist()
        shots.append(shot)
    dest=folder/layout
    dest.mkdir(exist_ok=True)
    capture(dest,source,dict(seed=261125482,sha256=protocol['motion_sha256']),camera_shots=shots)
