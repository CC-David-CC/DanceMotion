"""Assemble six separately actuated performances for a frozen group-camera transfer test."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
out=root/'transfer-scenes/physical-six'
out.mkdir(exist_ok=True,parents=True)
manifest=json.loads((root/'pose-evaluation-shared/wrist-model/manifest.json').read_text())
excluded={digest for fold in manifest['folds'] for digest in fold['source_motion_sha256']}
tracks=[]
arrays=[]
times=[]
for i,run in enumerate(sorted((root.parent/'standing-set/candidates').glob('*/standing-controller-50hz-d450-world-arms2x'))):
    with np.load(run.parent/'motion.npz') as native:
        source=hashlib.sha256(native['positions_y_up'].tobytes()).hexdigest()
    assert source not in excluded
    with np.load(run/'motion.npz') as data:
        p=data['positions_y_up'].copy()
        times.append(data['time_s'].copy())
    offset=np.array([(i%3-1)*1.65,0,(i//3-.5)*1.7])-p[0,0]*[1,0,1]
    arrays.append(p+offset)
    tracks.append(dict(id=f'dancer_{i+1:03}',source=run.parent.name,native_positions_sha256=source,
                       realized_file_sha256=hashlib.sha256((run/'motion.npz').read_bytes()).hexdigest(),
                       translation_m=offset.tolist()))
assert len(arrays)==6
n=min(map(len,arrays))
for t in times:np.testing.assert_allclose(t[:n],times[0][:n],atol=1e-8)
np.savez_compressed(out/'world-motion.npz',positions_y_up=np.stack([p[:n] for p in arrays],axis=1),time_s=times[0][:n])
(out/'scene.json').write_text(json.dumps(dict(tracks=tracks,frames=n,fps=50,world_sha256=hashlib.sha256((out/'world-motion.npz').read_bytes()).hexdigest()),indent=2)+'\n')
