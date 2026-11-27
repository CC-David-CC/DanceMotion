"""Compose the reserved realized take with a delayed instance and render both views."""
from pathlib import Path
import json
import sys
import subprocess
import os
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
motion=bank.parents[1]
sys.path.insert(0,str(motion))
from cesium_skin import faces,skin
base=motion/'ensemble-pilot/skinned-crossing'
reference=json.loads((base/'anchored/placement/wave/scene.json').read_text())
source,=[r for r in json.loads((bank/'inventory.json').read_text()) if r['split']=='test' and r['duplicate_of'] is None]
with np.load(bank/'vitpose-fusion.npz') as f:
    assert source['native_positions_sha256'] not in f['source_hashes']
clip=bank/f"clearance-{source['seed']}"/'standing-controller-50hz-d450-world-arms2x/motion.npz'
with np.load(clip) as f:
    seq=f['positions_y_up'][...,[0,2,1]]*[1,-1,1]
    t=f['time_s']
indices=np.arange(0,len(seq)-35,5)
tracks=[dict(id='early',offset_m=[-.50,0,0],source_offset_ticks=35),dict(id='late',offset_m=[.50,0,0],source_offset_ticks=0)]
xyz=np.stack([seq[indices+tr['source_offset_ticks']]+tr['offset_m'] for tr in tracks],axis=1)
dst=here/'capture'
dst.mkdir(exist_ok=True)
verts=np.array([[skin(p,1.) for p in frame] for frame in xyz],np.float32)
np.savez_compressed(dst/'mesh.npz',vertices=verts,faces=faces,xyz=xyz)
shots=[]
for view in ('front','orbit'):
    shot=next(s for s in reference['shots'] if s['view']==view)
    cam=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
    q=xyz@cam[:,:3].T+cam[:,3]
    np.save(dst/(view+'-targets.npy'),q[...,:2]/q[...,2:])
    shots.extend(dict(shot,tick=i,time_s=float(t[k]-t[0]),source_ticks=[int(k+35),int(k)]) for i,k in enumerate(indices))
colors=[[.8,.28,.28,1],[.20,.75,.22,1]]
(dst/'scene.json').write_text(json.dumps(dict(shots=shots,tracks=tracks,source=source,materials=[dict(color=c) for c in colors])))
link=here/'render_blender.py'
if not link.exists():
    link.symlink_to(os.path.relpath(motion.parents[1]/'DanceMotion-Kimodo-Pilot/render_blender.py',here))
with (dst/'blender.log').open('w') as log:
    subprocess.run(['blender','-b','-t','8','--python-exit-code','1','-P',base/'render.py','--',dst],stdout=log,stderr=subprocess.STDOUT,check=True)
assert len(json.loads((dst/'capture.json').read_text()))==len(shots)
