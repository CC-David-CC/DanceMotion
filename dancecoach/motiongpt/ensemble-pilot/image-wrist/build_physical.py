"""Compose independently actuated size variants; retain all trajectories used to train."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
scene=root/'physical-training-scenes/size-six'
scene.mkdir(exist_ok=True,parents=True)
held_out=set(json.loads((root/'image-wrist/split.json').read_text())['test'])
arrays=[]
tracks=[]
times=[]
for family,source in enumerate(['raise-right','candidates/open-arms-261125650','candidates/right-wave-261125483']):
    folder=root.parent/'standing-set'/source
    with np.load(folder/'motion.npz') as f: digest=hashlib.sha256(f['positions_y_up'].tobytes()).hexdigest()
    assert digest not in held_out
    for j,(scale,arm) in enumerate([(0.9,1.05),(1.1,.95)]):
        run=folder/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arm}-scaled-gains/motion.npz'
        with np.load(run) as data:
            p=data['positions_y_up']
            t=data['time_s']
        offset=np.array([(family-1)*1.65,0,(j-.5)*1.7])-p[0,0]*[1,0,1]
        arrays.append(p+offset)
        times.append(t)
        length=np.linalg.norm(p[:,21]-p[:,19],axis=1)+np.linalg.norm(p[:,19]-p[:,17],axis=1)
        tracks.append(dict(id=f'dancer_{len(tracks)+1:03}',source=source,body_scale=scale,arm_scale=arm,
            measured_arm_length_m=float(np.median(length)),translation_m=offset.tolist(),native_positions_sha256=digest,
            realized_path=str(run.relative_to(root.parent)),realized_file_sha256=hashlib.sha256(run.read_bytes()).hexdigest()))
n=min(map(len,arrays))
for t in times:np.testing.assert_allclose(t[:n],times[0][:n],atol=1e-8)
assert n>=54
np.savez_compressed(scene/'world-motion.npz',positions_y_up=np.stack([a[:n] for a in arrays],axis=1),time_s=times[0][:n])
(scene/'scene.json').write_text(json.dumps(dict(tracks=tracks,frames=n,fps=50,world_sha256=hashlib.sha256((scene/'world-motion.npz').read_bytes()).hexdigest()),indent=2)+'\n')
print(n,[round(t['measured_arm_length_m'],3) for t in tracks])
