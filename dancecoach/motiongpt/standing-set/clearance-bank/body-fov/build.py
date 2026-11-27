"""Cross two dancer statures with three focal lengths on the same generated motion."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from capture import capture

images={}
for size in (.9,1.1):
    original=here.parent/'body-transfer'/f'body-{size}-arm-1.0'
    scene=json.loads((original/'capture/scene.json').read_text())
    trajectory,=original.glob('standing-*/motion.npz')
    for factor in (.8,1.2):
        folder=here/f'{original.name}-focal-{factor}'
        folder.mkdir(exist_ok=True)
        shots=[]
        for view in ('front','orbit'):
            shot=next(s for s in scene['shots'] if s['view']==view)
            k=np.array(shot['K'])
            k[0,0]*=factor
            k[1,1]*=factor
            shots.append(dict(shot,K=k.tolist()))
        capture(folder,trajectory,dict(scene['source'],focal_multiplier=factor),size,camera_shots=shots)
        with np.load(original/'capture/mesh.npz') as src,np.load(folder/'capture/mesh.npz') as modified:
            np.testing.assert_array_equal(src['xyz'],modified['xyz'])
            np.testing.assert_array_equal(src['vertices'],modified['vertices'])
        for row in json.loads((folder/'capture/capture.json').read_text()):
            view,tick=row['view'],row['tick']
            path=folder/'capture'/view/f'{tick:04d}.png'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'] and row['max_joint_residual_px']<.002
            key=hashlib.sha256(str(path.relative_to(here)).encode()).hexdigest()+'.png'
            images[key]=dict(clip=folder.name,view=view,tick=tick)
assert len(images)==96
(here/'images.json').write_text(json.dumps(images))
