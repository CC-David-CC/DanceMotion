"""Place two actuated performances at fixed offsets. The orbit creates the image crossing."""
import json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'crossing-scenes/orbit-two'
out.mkdir(parents=True,exist_ok=True)
info=json.loads((root/'transfer-scenes/physical-six/scene.json').read_text())
with np.load(root/'transfer-scenes/physical-six/world-motion.npz') as m:
    times=m['time_s'][:101].copy()
    positions=m['positions_y_up'][:101,[0,3]].copy()
tracks=[]
for i,idx in enumerate([0,3]):
    t=info['tracks'][idx].copy()
    shift=np.array([(-.68,.68)[i],0,0])-positions[0,i,0]*[1,0,1]
    positions[:,i]+=shift
    t['translation_m']=(shift+t['translation_m']).tolist()
    tracks.append(t)
np.savez_compressed(out/'world-motion.npz',positions_y_up=positions,time_s=times)
(out/'scene.json').write_text(json.dumps(dict(tracks=tracks,frames=101,fps=50,world_sha256=hashlib.sha256((out/'world-motion.npz').read_bytes()).hexdigest()),indent=2)+'\n')
